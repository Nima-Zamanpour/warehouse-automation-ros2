"""Runs the behavior tree. The station must be running.

    ./cell.sh behavior [tree_file:=/ws/src/cell_behavior/trees/cell.xml]
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

TREES = Path(get_package_share_directory("cell_behavior")) / "trees"


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("tree_file", default_value=str(TREES / "cell.xml")),
            Node(
                package="cell_behavior",
                executable="cell_behavior_node",
                parameters=[{"use_sim_time": True, "tree_file": LaunchConfiguration("tree_file")}],
                output="screen",
            ),
        ]
    )
