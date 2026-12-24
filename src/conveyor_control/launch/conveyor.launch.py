"""Control of the conveyor, and the places of its parts in TF."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    urdf = Path(get_package_share_directory("cell_description")) / "urdf" / "conveyor.urdf"
    clock = {"use_sim_time": True}
    return LaunchDescription(
        [
            Node(package="conveyor_control", executable="conveyor_node", parameters=[clock], output="screen"),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                namespace="conveyor",
                parameters=[clock, {"robot_description": urdf.read_text()}],
            ),
            # The origin of the conveyor is the foot of the bin arm
            Node(
                package="tf2_ros", executable="static_transform_publisher", name="conveyor_in_world",
                arguments=["--frame-id", "world", "--child-frame-id", "conveyor"],
            ),
        ]
    )  # fmt: skip
