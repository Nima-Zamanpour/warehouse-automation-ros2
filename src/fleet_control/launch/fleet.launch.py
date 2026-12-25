"""Fleet control, and SLAM, Nav2 and the transport program for each mobile robot."""

import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

WORKSPACE = Path(os.environ.get("CELL_WORKSPACE", "/ws"))
ROBOTS = ("amr1", "amr2")  # as in warehouse.yaml


def generate_launch_description():
    share = Path(get_package_share_directory("fleet_control"))
    clock = {"use_sim_time": True}
    return LaunchDescription(
        [
            DeclareLaunchArgument("keepout_map", default_value=str(share / "maps" / "warehouse_keepout.yaml")),
            DeclareLaunchArgument("shelves", default_value="stock1 stock2", description="places with a shelf at the start"),
            Node(
                package="fleet_control", executable="fleet_node.py", output="screen",
                parameters=[clock, {"shelves": LaunchConfiguration("shelves")}],
            ),
            *(
                GroupAction(
                    [
                        IncludeLaunchDescription(
                            str(WORKSPACE / "isaacimi" / "examples" / "launch" / "nav2_evorobot.launch.py"),
                            launch_arguments={
                                "robot": robot, "slam_scan": "scan_static",
                                "keepout_map": LaunchConfiguration("keepout_map"),
                            }.items(),
                        ),
                        Node(
                            package="fleet_control", executable="robot_filter_node.py", arguments=["--robot", robot],
                            output="screen",
                        ),
                        Node(
                            package="fleet_control", executable="transporter_node.py", arguments=["--robot", robot],
                            output="screen",
                        ),
                    ]
                )
                for robot in ROBOTS
            ),
        ]
    )  # fmt: skip
