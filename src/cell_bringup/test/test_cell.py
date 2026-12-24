"""The whole cell: the transporter brings the shelf with SLAM and Nav2, and the cubes of a bin are sorted."""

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
from sorting import EXIT, Truth, cubes_in, misplaced, run_tree  # noqa: E402

SLOTS = os.environ.get("SLOTS", "middle_left").split(";")
ARM_POSITION = (2.5, 4.0)  # in the map


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                [FindPackageShare("cell_bringup"), "/launch/cell.launch.py"],
                launch_arguments={"headless": "true", "speed": "2", "seed": os.environ.get("SEED", "1")}.items(),
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestCell(unittest.TestCase):
    def test_shelf_is_brought_and_cubes_are_sorted(self):
        rclpy.init()
        truth = Truth(ARM_POSITION)
        before, bins = truth.positions("conveyor"), truth.positions("bin_arm")
        expected = set().union(*(cubes_in(bins[slot], before) for slot in SLOTS))
        self.assertGreaterEqual(len(expected), 2 * len(SLOTS))

        tree = run_tree("Cell", SLOTS, timeout=240 + 100 * len(SLOTS))
        print(tree.stdout[-6000:])
        self.assertEqual(tree.returncode == 0 and "ended with SUCCESS" in tree.stdout, True, tree.stderr)

        after, bins = truth.positions("conveyor"), truth.positions("bin_arm")
        self.assertEqual(misplaced({name: after[name] for name in expected}), {})
        for slot in SLOTS:
            self.assertGreater(bins[slot][1], EXIT - 0.31)
        print(f"{len(expected)} cubes sorted")
        rclpy.shutdown()
