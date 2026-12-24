"""The behavior tree empties a delivered shelf: bins to the conveyor, cubes into the boxes of their colour."""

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

SLOTS = os.environ.get("SLOTS", "middle_left;top_right").split(";")


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                [FindPackageShare("cell_bringup"), "/launch/station.launch.py"],
                launch_arguments={"headless": "true", "speed": "2", "seed": os.environ.get("SEED", "1")}.items(),
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestStation(unittest.TestCase):
    def test_cubes_are_sorted(self):
        rclpy.init()
        truth = Truth()
        before, bins = truth.positions("conveyor"), truth.positions("bin_arm")
        expected = set().union(*(cubes_in(bins[slot], before) for slot in SLOTS))
        self.assertGreaterEqual(len(expected), 2 * len(SLOTS))

        # The first slot comes twice. The second time it is empty, and the tree has to go on.
        tree = run_tree("Station", [SLOTS[0], *SLOTS], timeout=150 + 60 * len(SLOTS))
        print(tree.stdout[-6000:])
        self.assertEqual(tree.returncode == 0 and "ended with SUCCESS" in tree.stdout, True, tree.stderr)

        after, bins = truth.positions("conveyor"), truth.positions("bin_arm")
        self.assertEqual(misplaced({name: after[name] for name in expected}), {})
        for slot in SLOTS:
            self.assertGreater(bins[slot][1], EXIT - 0.31)  # it has left the sorting place
            self.assertAlmostEqual(bins[slot][2], 0.838, delta=0.01)
        print(f"{len(expected)} cubes sorted")
        rclpy.shutdown()
