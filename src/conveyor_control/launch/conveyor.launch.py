"""Control of the conveyor, and the places of its parts in TF."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start(context):
    outlet = LaunchConfiguration("outlet").perform(context) == "true"
    name = "conveyor_line" if outlet else "conveyor"
    urdf = Path(get_package_share_directory("cell_description")) / "urdf" / f"{name}.urdf"
    clock = {"use_sim_time": True}
    return [
        Node(
            package="conveyor_control", executable="conveyor_node", parameters=[clock, {"outlet": outlet}],
            output="screen",
        ),
        Node(
            package="robot_state_publisher", executable="robot_state_publisher", namespace="conveyor",
            parameters=[clock, {"robot_description": urdf.read_text()}],
        ),
        # The origin of the conveyor is the foot of the bin arm
        Node(
            package="tf2_ros", executable="static_transform_publisher", name="conveyor_in_world",
            arguments=["--frame-id", "world", "--child-frame-id", "conveyor"],
        ),
    ]  # fmt: skip


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("outlet", default_value="false", description="hand the bins over to the network"),
            OpaqueFunction(function=start),
        ]
    )
