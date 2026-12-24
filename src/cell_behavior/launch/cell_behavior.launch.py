"""Runs the behavior tree. The cell or the station must be running.

    ./cell.sh behavior [tree:=Station] [slots:="top_left;top_right"]
"""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

TREES = Path(get_package_share_directory("cell_behavior")) / "trees"
ALL_SLOTS = "middle_left;middle_right;top_left;top_right;bottom_left;bottom_right"


def generate_launch_description():
    arguments = {"tree_file": str(TREES / "cell.xml"), "tree": "Cell", "slots": ALL_SLOTS}
    parameters = {name: ParameterValue(LaunchConfiguration(name), value_type=str) for name in arguments}
    return LaunchDescription(
        [
            *(DeclareLaunchArgument(name, default_value=value) for name, value in arguments.items()),
            Node(
                package="cell_behavior",
                executable="cell_behavior_node",
                parameters=[{"use_sim_time": True, **parameters}],
                output="screen",
            ),
        ]
    )
