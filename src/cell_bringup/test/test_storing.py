"""The storing arm fills an empty shelf with six bins from three lanes."""

import os
import sys
import unittest
from pathlib import Path

import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.substitutions import FindPackageShare

sys.path.insert(0, str(Path(__file__).parent))
from sorting import Truth, run_tree  # noqa: E402

SLOTS = os.environ.get("SLOTS", "top_left;top_right;middle_left;middle_right;bottom_left;bottom_right").split(";")
FLOORS = {"bottom": 0.32, "middle": 0.90, "top": 1.49}  # m, heights of the levels


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                [FindPackageShare("cell_bringup"), "/launch/storing_station.launch.py"],
                launch_arguments={"headless": "true", "speed": "3", "seed": os.environ.get("SEED", "1")}.items(),
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestStoring(unittest.TestCase):
    def test_bins_are_stored(self):
        rclpy.init()
        truth = Truth()
        before = truth.positions("network")
        tree = run_tree("StoringStation", SLOTS, 60 + 90 * len(SLOTS), "line:=storing")
        print(tree.stdout[-9000:])
        after = truth.positions("network")
        for name, (x, y, z) in sorted(after.items()):
            if name.startswith(("bin", "shelf")):
                print(f"{name}: x {x:.3f}, y {y:.3f}, z {z:.3f}")
        self.assertEqual(tree.returncode == 0 and "ended with SUCCESS" in tree.stdout, True, tree.stderr)

        shelf = after["shelf"]
        self.assertLess(max(abs(a - b) for a, b in zip(shelf, before["shelf"])), 0.01, "The shelf was pushed")
        stored = {
            name: next((level for level, floor in FLOORS.items() if 0 < p[2] - floor < 0.12), None)
            for name, p in after.items()
            if name.startswith("bin") and max(abs(p[0] - shelf[0]) - 0.25, abs(p[1] - shelf[1]) - 0.04) < 0
        }
        print(stored)
        self.assertEqual(len(stored), len(SLOTS))
        self.assertNotIn(None, stored.values())

        # No cube fell out
        for name, cube in after.items():
            if name.startswith(("bin", "shelf")):
                continue
            home = [b for b, p in before.items() if b.startswith("bin") and _inside(before[name], p)][0]
            self.assertTrue(_inside(cube, after[home]), f"{name} is not in {home}")
        rclpy.shutdown()


def _inside(cube, bin_position) -> bool:
    return all(abs(a - b) < limit for a, b, limit in zip(cube, bin_position, (0.22, 0.32, 0.12)))
