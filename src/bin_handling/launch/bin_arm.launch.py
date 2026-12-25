"""The arm that takes the bins out of the shelf."""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("settings", default_value="station.yaml"),
            IncludeLaunchDescription(
                [FindPackageShare("arm_control"), "/launch/arm.launch.py"],
                launch_arguments={
                    "name": "bin_arm",
                    "package": "bin_handling",
                    "executable": "bin_handling_node",
                    "namespace": "",
                    "rviz": LaunchConfiguration("rviz"),
                    "settings": LaunchConfiguration("settings"),
                }.items(),
            ),
        ]
    )
