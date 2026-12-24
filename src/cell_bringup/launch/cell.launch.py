"""The whole cell: both arms, the conveyor, and the transporter of isaacimi with SLAM and Nav2, in one simulation.

    ros2 launch cell_bringup cell.launch.py [headless:=true] [rviz:=true] [speed:=1] [seed:=1]
"""

import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare

WORKSPACE = Path(os.environ.get("CELL_WORKSPACE", "/ws"))
DESCRIPTION = WORKSPACE / "src" / "cell_description"
TRANSPORTER = WORKSPACE / "isaacimi" / "examples"
ARM_POSITION = ("2.5", "4.0")  # as in cell.yaml


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="false"),
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("speed", default_value="1"),
            DeclareLaunchArgument("seed", default_value="1"),
            DeclareLaunchArgument("blueprint", default_value=str(DESCRIPTION / "scenes" / "cell.yaml")),
            IncludeLaunchDescription(
                [FindPackageShare("cell_bringup"), "/launch/station.launch.py"],
                launch_arguments={
                    "shelves": "all",
                    **{name: LaunchConfiguration(name) for name in ("headless", "rviz", "speed", "seed", "blueprint")},
                }.items(),
            ),
            # Where the arm stands in the map of the transporter. This connects the two robots.
            Node(
                package="tf2_ros", executable="static_transform_publisher", name="arm_in_map",
                arguments=["--x", ARM_POSITION[0], "--y", ARM_POSITION[1], "--frame-id", "map", "--child-frame-id", "world"],
            ),
            IncludeLaunchDescription(
                str(TRANSPORTER / "launch" / "nav2_evorobot.launch.py"),
                launch_arguments={"keepout_map": str(DESCRIPTION / "maps" / "cell_keepout.yaml")}.items(),
            ),
            ExecuteProcess(
                cmd=[sys.executable, str(TRANSPORTER / "nodes" / "shelf_transport_node.py"), "--nav2"], output="screen"
            ),
        ]
    )  # fmt: skip
