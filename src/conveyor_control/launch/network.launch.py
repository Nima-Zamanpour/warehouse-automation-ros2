"""Control of the conveyor network, with the camera that reads the colour of the bins."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    settings = Path(get_package_share_directory("conveyor_control")) / "config" / "network.yaml"
    clock = {"use_sim_time": True}
    return LaunchDescription(
        [
            Node(
                package="conveyor_control", executable="network_node", parameters=[clock, str(settings)], output="screen"
            ),
            Node(package="cube_sorting", executable="read_color_node.py", parameters=[clock], output="screen"),
        ]
    )
