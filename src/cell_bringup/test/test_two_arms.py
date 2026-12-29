"""Two arms sort the cubes of one bin after the other, until each bin has only cubes of its main colour."""

import collections
import math
import os
import sys
import threading
import unittest
from pathlib import Path

import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.substitutions import FindPackageShare
from sensor_msgs.msg import JointState

sys.path.insert(0, str(Path(__file__).parent))
from arm_distance import JOINTS, capsules, distance  # noqa: E402
from sorting import EXIT, SORTING_Y, Truth, cubes_in, misplaced, run_tree  # noqa: E402

SLOTS = os.environ.get("SLOTS", "middle_left").split(";")
FEET = {"sorter": ((-0.55, SORTING_Y), 0.0), "sorter2": ((0.55, SORTING_Y), math.pi)}
CLEAR = 0.05  # m, always between the arms


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    arguments = {"headless": "true", "two_arms": "true", "speed": "2", "seed": os.environ.get("SEED", "1")}
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                [FindPackageShare("cell_bringup"), "/launch/station.launch.py"], launch_arguments=arguments.items()
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class Watcher:
    """Measures the distance between the arms while they work."""

    def __init__(self) -> None:
        self.node = rclpy.create_node("watcher")
        self.angles, self.closest, self.samples, self.travel = {}, math.inf, 0, collections.Counter()
        for arm in FEET:
            topic = f"/{arm}/simulated_joint_states"
            self.node.create_subscription(JointState, topic, lambda message, arm=arm: self.on_state(arm, message), 1)
        self.executor = rclpy.executors.SingleThreadedExecutor()
        self.executor.add_node(self.node)
        threading.Thread(target=self.executor.spin, daemon=True).start()

    def on_state(self, arm: str, message: JointState) -> None:
        now = dict(zip(message.name, message.position))
        angles = [now[joint] for joint in JOINTS]
        self.travel[arm] += sum(abs(a - b) for a, b in zip(angles, self.angles.get(arm, angles)))
        self.angles[arm] = angles
        if len(self.angles) == 2 and arm == "sorter":
            self.samples += 1
            self.closest = min(self.closest, distance(*(capsules(self.angles[a], *FEET[a]) for a in FEET)))


class TestTwoArms(unittest.TestCase):
    def test_one_colour_stays_in_each_bin(self):
        rclpy.init()
        truth = Truth()
        before, bins = truth.positions("conveyor"), truth.positions("bin_arm")
        content = {slot: cubes_in(bins[slot], before) for slot in SLOTS}
        main = {}
        for slot, cubes in content.items():
            self.assertEqual(len(cubes), 10, slot)
            main[slot] = collections.Counter(name.split("_")[0] for name in cubes).most_common(1)[0][0]

        watcher = Watcher()
        tree = run_tree("StationOneColor", SLOTS, timeout=150 + 90 * len(SLOTS))
        print(tree.stdout[-6000:])
        print(f"smallest distance between the arms: {watcher.closest:.3f} m, from {watcher.samples} samples")
        print("joint travel in rad:", {arm: round(value, 1) for arm, value in watcher.travel.items()})
        self.assertEqual(tree.returncode == 0 and "ended with SUCCESS" in tree.stdout, True, tree.stderr)
        self.assertGreater(watcher.samples, 500)
        self.assertGreater(watcher.closest, CLEAR)
        self.assertGreater(min(watcher.travel.values()), 5.0)  # both have worked

        after, bins = truth.positions("conveyor"), truth.positions("bin_arm")
        sorted_out = {}
        for slot, cubes in content.items():
            x, y, z = bins[slot]
            self.assertGreater(y, EXIT - 0.31)  # it has left the sorting place. Its long side is along y now.
            stay = {n for n in cubes if n.startswith(main[slot])}
            here = {n: after[n] for n in cubes}
            inside = {n for n, c in here.items() if abs(c[0] - x) < 0.2 and abs(c[1] - y) < 0.3 and c[2] > 0.72}
            self.assertEqual(inside, stay, slot)
            sorted_out |= {name: after[name] for name in cubes - stay}
        self.assertEqual(misplaced(sorted_out, two_arms=True), {})
        print(f"{len(sorted_out)} cubes sorted out of {len(SLOTS)} bins")
        rclpy.shutdown()
