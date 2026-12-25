"""Runs the behavior tree. The cell or the station must be running.

    ./cell.sh behavior [tree:=Station] [slots:="top_left;top_right"]

In the factory, there is one for each line, with the places from which the shelf comes and where it goes:

    ./cell.sh behavior tree:=Line line:=line1 source:=stock1 next:=storing

And one for the storing arm, with the places for the full shelves:

    ./cell.sh behavior tree:=Store line:=storing goals:="full1;full2"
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
    arguments |= {"line": "", "source": "", "next": "", "goals": ""}
    parameters = {name: ParameterValue(LaunchConfiguration(name), value_type=str) for name in arguments}
    return LaunchDescription(
        [
            *(DeclareLaunchArgument(name, default_value=value) for name, value in arguments.items()),
            Node(
                package="cell_behavior",
                executable="cell_behavior_node",
                namespace=LaunchConfiguration("line"),
                parameters=[{"use_sim_time": True, **parameters}],
                output="screen",
            ),
        ]
    )
