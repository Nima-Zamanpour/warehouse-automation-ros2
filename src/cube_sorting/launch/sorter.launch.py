"""The arm that sorts the cubes, and the detection of the cubes.

For a second arm, set two_arms:=true and start second_sorter.launch.py as well.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import IfElseSubstitution, LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue
from launch_ros.substitutions import FindPackageShare

POSITION = ("-0.55", "2.7")  # from the foot of the bin arm, as in the scenes


def generate_launch_description():
    arms = IfElseSubstitution(LaunchConfiguration("two_arms"), "[sorter, sorter2]", "[sorter]")
    return LaunchDescription(
        [
            DeclareLaunchArgument("two_arms", default_value="false"),
            IncludeLaunchDescription(
                [FindPackageShare("arm_control"), "/launch/arm.launch.py"],
                launch_arguments={
                    "name": "sorter",
                    "package": "cube_sorting",
                    "executable": "cube_sorting_node",
                    "namespace": "sorter",
                    "rviz": "false",
                }.items(),
            ),
            Node(
                package="cube_sorting", executable="sorting_team_node.py", output="screen",
                parameters=[{"use_sim_time": True, "arms": ParameterValue(arms, value_type=list[str])}],
            ),
            Node(
                package="cube_sorting", executable="find_cube_node.py", parameters=[{"use_sim_time": True}],
                output="screen",
            ),
            Node(
                package="tf2_ros", executable="static_transform_publisher", name="sorter_in_world",
                arguments=["--x", POSITION[0], "--y", POSITION[1], "--frame-id", "world",
                           "--child-frame-id", "sorter_foot"],
            ),
        ]
    )  # fmt: skip
