"""Two lines hand over twelve bins. The network merges them and sends each one into the lane of its colour."""

import os
import time
import unittest

import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from cell_interfaces.action import RunConveyor
from cell_interfaces.msg import NetworkState
from geometry_msgs.msg import PointStamped
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.substitutions import FindPackageShare
from rclpy.action import ActionClient

LANES = {"blue": -4.35, "green": -5.0, "yellow": -5.65}  # x in the map
END = 11.21  # y, where the lanes end
LINES = ("line1", "line2")


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                [FindPackageShare("cell_bringup"), "/launch/network.launch.py"],
                launch_arguments={"headless": "true", "speed": "0", "seed": os.environ.get("SEED", "1")}.items(),
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestNetwork(unittest.TestCase):
    def setUp(self):
        rclpy.init()
        self.node = rclpy.create_node("test_network")
        self.clients = {line: ActionClient(self.node, RunConveyor, f"/{line}/run_conveyor") for line in LINES}
        self.positions, self.subscriptions, self.state = {}, {}, None
        self.left = {line: [] for line in LINES}
        self.running = {}
        self.node.create_subscription(NetworkState, "/network/state", self.on_state, 10)

    def tearDown(self):
        rclpy.shutdown()

    def on_state(self, message):
        self.state = message
        self.assertEqual(message.fault, "")

    def find_bins(self):
        prefix = "/network/true_position/"
        for topic, _ in self.node.get_topic_names_and_types():
            if topic.startswith(prefix) and topic not in self.subscriptions:
                name = topic.removeprefix(prefix)
                self.subscriptions[topic] = self.node.create_subscription(
                    PointStamped, topic, lambda m, name=name: self.positions.update({name: m.point}), 1
                )

    def feed(self, line):
        """Let the line send its next bin as soon as the last one has gone."""
        call = self.running.get(line)
        if call is None:
            if len(self.left[line]) < 12 and self.clients[line].server_is_ready():
                target = RunConveyor.Goal.TO_EXIT if len(self.left[line]) % 2 else RunConveyor.Goal.TO_SORTING
                self.running[line] = self.clients[line].send_goal_async(RunConveyor.Goal(target=target))
        elif isinstance(call.result(), type(None)):
            return
        elif hasattr(call.result(), "get_result_async"):
            self.running[line] = call.result().get_result_async()
        else:
            self.assertEqual(call.result().result.error.value, 0, call.result().result.error.message)
            self.left[line].append(time.monotonic())
            self.running[line] = None

    def test_bins_are_separated_by_colour(self):
        end = time.monotonic() + 200
        smallest = 1.0
        next_look, moved = 0.0, time.monotonic()
        while time.monotonic() < end:
            rclpy.spin_once(self.node, timeout_sec=0.05)
            if len(self.positions) < 12 and time.monotonic() > next_look:
                self.find_bins()
                next_look = time.monotonic() + 1
            for line in LINES:
                self.feed(line)
            if len(self.positions) == 12:
                smallest = min(smallest, self.smallest_gap())
                if all(self.is_in_lane(name) for name in self.positions) and self.is_quiet():
                    break
            if not self.is_quiet() or not all(len(left) == 12 for left in self.left.values()):
                moved = time.monotonic()
            elif time.monotonic() - moved > 10:
                break  # nothing will change any more
        for name, point in sorted(self.positions.items()):
            print(f"{name}: x {point.x:.3f}, y {point.y:.3f}, z {point.z:.3f}")
        print(f"smallest distance between two bins that moved: {smallest:.2f}")
        self.assertEqual(len(self.positions), 12)
        for name in self.positions:
            self.assertTrue(self.is_in_lane(name), name)
        self.assertGreater(smallest, 0.0)

    def smallest_gap(self) -> float:
        """Free space between the closest two bins on the network. All bins keep their direction."""
        points = [p for p in self.positions.values() if p.y > 7.3]
        gaps = [
            max(abs(a.x - b.x) - 0.4, abs(a.y - b.y) - 0.6) for i, a in enumerate(points) for b in points[:i]
        ]  # fmt: skip
        return min(gaps, default=1.0)

    def is_in_lane(self, name) -> bool:
        point = self.positions[name]
        return abs(point.x - LANES[name.rpartition("_")[2]]) < 0.06 and END + 0.28 < point.y < 14.2 and point.z > 0.8

    def is_quiet(self) -> bool:
        moving = (NetworkState.RECEIVING, NetworkState.SENDING)
        return self.state is not None and not any(state in moving for state in self.state.states)
