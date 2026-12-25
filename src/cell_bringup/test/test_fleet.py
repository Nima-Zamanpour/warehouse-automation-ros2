"""Two mobile robots bring two shelves at the same time, and take them away again. They never come close."""

import math
import os
import time
import unittest

import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from cell_interfaces.action import MoveShelf
from geometry_msgs.msg import PointStamped
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.substitutions import FindPackageShare
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.parameter import Parameter
from rosgraph_msgs.msg import Clock

ROBOTS = ("amr1", "amr2")
# Both shelves go to a line. As soon as they are there, the next orders are already waiting.
ORDERS = [("stock1", "line1"), ("stock2", "line2"), ("line1", "full1"), ("line2", "full2")]
PLACES = {"line1": (3.98, 4.0), "line2": (7.78, 4.0), "full1": (-7.2, 2.0), "full2": (-7.2, 0.0)}
TIMEOUT = 700  # s of the simulation
EMPTY, LOADED = 0.47, 0.62  # m, radius of a robot without and with a shelf


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                [FindPackageShare("cell_bringup"), "/launch/factory.launch.py"],
                launch_arguments={
                    "arms": "false", "headless": "true", "speed": os.environ.get("SPEED", "2"),
                    "seed": os.environ.get("SEED", "1"),
                }.items(),
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )  # fmt: skip


class TestFleet(unittest.TestCase):
    def test_four_orders(self):
        rclpy.init()
        node = rclpy.create_node("test_fleet", parameter_overrides=[Parameter("use_sim_time", value=True)])
        robots, shelves, loaded = {}, {}, set()
        closest = [math.inf, None]  # free space between the robots, and where they were
        node.create_subscription(Clock, "/clock", lambda _: None, 1)

        def on_robot(message, name):
            robots[name] = message.pose.pose.position
            if len(robots) == len(ROBOTS):
                a, b = robots.values()
                space = math.hypot(a.x - b.x, a.y - b.y) - sum(LOADED if n in loaded else EMPTY for n in ROBOTS)
                if space < closest[0]:
                    closest[:] = space, (round(a.x, 1), round(a.y, 1), round(b.x, 1), round(b.y, 1), sorted(loaded))

        for name in ROBOTS:
            node.create_subscription(Odometry, f"/{name}/ground_truth", lambda m, name=name: on_robot(m, name), 10)
        for name in ("shelf_stock1", "shelf_stock2"):
            topic = f"/network/true_position/{name}"
            node.create_subscription(PointStamped, topic, lambda m, name=name: shelves.update({name: m.point}), 1)

        client = ActionClient(node, MoveShelf, "/move_shelf")
        self.assertTrue(client.wait_for_server(60))
        now = lambda: node.get_clock().now().nanoseconds * 1e-9  # noqa: E731
        while now() == 0 or len(shelves) < 2:
            rclpy.spin_once(node)

        start, wall = now(), time.monotonic()
        phases = {}

        def feedback(message, number):
            status = message.feedback.robot, message.feedback.phase
            if phases.get(number) != status:
                phases[number] = status
                if status[1] == "lifting":
                    loaded.add(status[0])
                elif status[1] == "leaving":
                    loaded.discard(status[0])
                print(f"{now() - start:6.1f} s  order {number}  {status[0]}: {status[1]}", flush=True)

        calls = []
        for number, (source, goal) in enumerate(ORDERS, 1):
            call = client.send_goal_async(
                MoveShelf.Goal(source=source, goal=goal), feedback_callback=lambda m, n=number: feedback(m, n)
            )
            rclpy.spin_until_future_complete(node, call)
            calls.append(call.result().get_result_async())
        while not all(call.done() for call in calls) and now() - start < TIMEOUT:
            rclpy.spin_once(node)
            if any(call.done() and call.result().result.error.value for call in calls):
                break
        print(f"{now() - start:.0f} s of simulation in {time.monotonic() - wall:.0f} s")
        print(f"There was always {closest[0]:.2f} m of free space between the robots, least at {closest[1]}")
        for name, point in shelves.items():
            print(f"{name}: x {point.x:.3f}, y {point.y:.3f}")
        for call in calls:
            self.assertTrue(call.done())
            self.assertEqual(call.result().result.error.message, "")
        self.assertGreater(closest[0], 0)
        for name, place in (("shelf_stock1", "full1"), ("shelf_stock2", "full2")):
            distance = math.dist((shelves[name].x, shelves[name].y), PLACES[place])
            self.assertLess(distance, 0.06, name)
        rclpy.shutdown()
