"""The transporter brings a shelf with SLAM and Nav2, and the arm puts a bin from it on the table."""

import os
import subprocess
import sys
import unittest
from pathlib import Path

import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import PointStamped
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource

SLOT = os.environ.get("SLOT", "middle_left")
DEMO = Path(__file__).resolve().parent.parent / "scripts" / "demo.py"
TABLE = (2.5, 3.0)  # in the map


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    launch = Path(get_package_share_directory("bin_handling")) / "launch" / "cell.launch.py"
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(str(launch)), launch_arguments={"headless": "true"}.items()
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestCell(unittest.TestCase):
    def test_bin_ends_on_the_table(self):
        demo = subprocess.run([sys.executable, str(DEMO), SLOT], capture_output=True, text=True, timeout=240)
        self.assertEqual(demo.returncode, 0, demo.stdout + demo.stderr)

        rclpy.init()
        node = rclpy.create_node("test_cell")
        positions = []
        node.create_subscription(PointStamped, f"/bin_arm/true_position/{SLOT}", positions.append, 1)
        while not positions:
            rclpy.spin_once(node, timeout_sec=1)
        node.destroy_node()
        rclpy.shutdown()

        point = positions[-1].point
        print(f"{SLOT}: off by {1000 * (point.x - TABLE[0]):.0f}, {1000 * (point.y - TABLE[1]):.0f} mm")
        self.assertAlmostEqual(point.x, TABLE[0], delta=0.04)
        self.assertAlmostEqual(point.y, TABLE[1], delta=0.04)
        self.assertAlmostEqual(point.z, 0.85, delta=0.02)
