"""The arm takes bins out of the shelf, in the simulation. The true positions of the bins are checked as well."""

import math
import os
import unittest

import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from action_msgs.msg import GoalStatus
from cell_interfaces.action import PlaceBin, TakeBin
from cell_interfaces.msg import ErrorCode
from geometry_msgs.msg import PointStamped, PoseStamped
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.substitutions import FindPackageShare
from rclpy.action import ActionClient
from std_srvs.srv import SetBool
from tf2_ros import Buffer, TransformException, TransformListener

SLOT = os.environ.get("SLOT", "middle_left")
OTHER_SLOT = "top_right" if SLOT != "top_right" else "top_left"
SHELF_X = 1.4975
WRONG_X = SHELF_X + float(os.environ.get("WRONG_X", "0.08"))
# A robot does not park a shelf exactly. With CLOSER=0.03 the arm works as if it stood 3 cm closer.
CLOSER = float(os.environ.get("CLOSER", "0"))


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                [FindPackageShare("cell_bringup"), "/launch/station.launch.py"],
                launch_arguments={"headless": "true"}.items()
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


def pose(x, y, z):
    message = PoseStamped()
    message.header.frame_id = "world"
    message.pose.position.x, message.pose.position.y, message.pose.position.z = x, y, z
    message.pose.orientation.w = 1.0
    return message


class TestBinHandling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rclpy.init()
        cls.node = rclpy.create_node("test_bin_handling")
        cls.positions = {}
        for slot in (SLOT, OTHER_SLOT):
            cls.node.create_subscription(
                PointStamped, f"bin_arm/true_position/{slot}",
                lambda message, slot=slot: cls.positions.update({slot: message.point}), 1,
            )  # fmt: skip
        cls.tf_buffer = Buffer()
        cls.tf_listener = TransformListener(cls.tf_buffer, cls.node)
        cls.suction = cls.node.create_client(SetBool, "bin_arm/suction")
        cls.take = ActionClient(cls.node, TakeBin, "take_bin")
        cls.place = ActionClient(cls.node, PlaceBin, "place_bin")
        assert cls.take.wait_for_server(60) and cls.place.wait_for_server(10)

    @classmethod
    def tearDownClass(cls):
        cls.node.destroy_node()
        rclpy.shutdown()

    def send(self, client, goal, on_phase=None):
        future = client.send_goal_async(goal, feedback_callback=on_phase)
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=10)
        self.assertTrue(future.result().accepted)
        future = future.result().get_result_async()
        rclpy.spin_until_future_complete(self.node, future, timeout_sec=90)
        self.assertTrue(future.done(), "The action took too long")
        return future.result()

    def position(self, slot):
        """Where the bin from this slot is now."""
        self.positions.pop(slot, None)
        while slot not in self.positions:
            rclpy.spin_once(self.node, timeout_sec=5)
        point = self.positions[slot]
        return point.x, point.y, point.z

    def watch_tilt(self, tilts):
        """Collect how far the bin is tilted, in degrees."""

        def measure():
            try:
                q = self.tf_buffer.lookup_transform("world", "tcp", rclpy.time.Time()).transform.rotation
            except TransformException:
                return
            up = 2 * (q.y * q.z + q.x * q.w)  # vertical part of the y axis of the tool
            tilts.append(math.degrees(math.acos(max(-1.0, min(1.0, up)))))

        return self.node.create_timer(0.05, measure)

    def test_1_bin_from_shelf_to_conveyor(self):
        shelf = pose(SHELF_X - CLOSER, 0.0, 0.0)
        answer = self.send(self.take, TakeBin.Goal(shelf=shelf, slot="attic"))
        self.assertEqual(answer.result.error.value, ErrorCode.INVALID_GOAL)
        answer = self.send(self.place, PlaceBin.Goal(place=pose(0.0, 1.0, 0.75)))
        self.assertEqual(answer.result.error.value, ErrorCode.INVALID_GOAL)

        # With this wrong pose of the shelf, one of its legs seems to be in the way. The arm leaves the bin in its slot.
        if not CLOSER:
            wrong = pose(WRONG_X, 0.0, 0.0)
            answer = self.send(self.take, TakeBin.Goal(shelf=wrong, slot=SLOT))
            self.assertEqual(answer.result.error.value, ErrorCode.NO_PATH, answer.result.error.message)

        answer = self.send(self.take, TakeBin.Goal(shelf=shelf, slot=SLOT))
        self.assertEqual(answer.status, GoalStatus.STATUS_SUCCEEDED, answer.result.error.message)

        # The edge of the bin would be inside the conveyor here
        beside = place_on_conveyor()
        beside.pose.position.x, beside.pose.position.z = 0.42, 0.60
        answer = self.send(self.place, PlaceBin.Goal(place=beside))
        self.assertEqual(answer.result.error.value, ErrorCode.NO_PATH, answer.result.error.message)

        tilts = []
        timer = self.watch_tilt(tilts)
        answer = self.send(self.place, PlaceBin.Goal(place=place_on_conveyor()))
        self.node.destroy_timer(timer)
        self.assertEqual(answer.status, GoalStatus.STATUS_SUCCEEDED, answer.result.error.message)
        carried = tilts[: len(tilts) * 2 // 3]  # at the end, the empty arm moves back

        x, y, z = self.position(SLOT)
        print(f"{SLOT}: off by {1000 * x:.0f}, {1000 * (y - 1):.0f}, {1000 * (z - 0.838):.0f} mm, tilted {max(carried):.0f} degrees")
        self.assertLess(max(carried), 20)
        self.assertAlmostEqual(x, 0.0, delta=0.03)
        self.assertAlmostEqual(y, 1.0, delta=0.03)
        self.assertAlmostEqual(z, 0.838, delta=0.005)  # stands on the conveyor: its centre of mass is 88 mm higher

        # The slot is empty now
        answer = self.send(self.take, TakeBin.Goal(shelf=shelf, slot=SLOT))
        self.assertEqual(answer.result.error.value, ErrorCode.NO_CONTACT, answer.result.error.message)

    def test_2_lost_bin_is_noticed(self):
        answer = self.send(self.take, TakeBin.Goal(shelf=pose(SHELF_X, 0.0, 0.0), slot=OTHER_SLOT))
        self.assertEqual(answer.status, GoalStatus.STATUS_SUCCEEDED, answer.result.error.message)

        def cut_vacuum(message):
            if message.feedback.phase == "Carrying the bin":
                self.node.create_timer(1.5, lambda: self.suction.call_async(SetBool.Request(data=False)))

        answer = self.send(self.place, PlaceBin.Goal(place=place_on_conveyor()), on_phase=cut_vacuum)
        self.assertEqual(answer.status, GoalStatus.STATUS_ABORTED)
        self.assertEqual(answer.result.error.value, ErrorCode.LOST, answer.result.error.message)


def place_on_conveyor():
    """On the conveyor, with the gripped side towards the arm."""
    message = pose(0.0, 1.0, 0.75)
    message.pose.orientation.z, message.pose.orientation.w = 0.70710678, 0.70710678
    return message
