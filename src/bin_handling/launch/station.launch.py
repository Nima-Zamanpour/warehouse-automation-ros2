"""The arm in the simulator, with a shelf that has already been delivered.

    ros2 launch bin_handling station.launch.py [headless:=true] [rviz:=true] [speed:=1]
"""

import os
import sys
from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, Shutdown
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import IfElseSubstitution, LaunchConfiguration

WORKSPACE = Path(os.environ.get("CELL_WORKSPACE", "/ws"))


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="false"),
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("speed", default_value="1"),
            DeclareLaunchArgument(
                "blueprint", default_value=str(WORKSPACE / "src" / "cell_description" / "scenes" / "station.yaml")
            ),
            ExecuteProcess(
                cmd=[
                    sys.executable, "-m", "isaacimi.cli", "sim", "run", LaunchConfiguration("blueprint"),
                    "--backend", "mujoco", "--speed", LaunchConfiguration("speed"),
                    IfElseSubstitution(LaunchConfiguration("headless"), "--headless", "--gui"),
                ],
                output="screen",
                on_exit=Shutdown(),
            ),
            IncludeLaunchDescription(
                PythonLaunchDescriptionSource(
                    str(Path(get_package_share_directory("bin_handling")) / "launch" / "bin_arm.launch.py")
                ),
                launch_arguments={"rviz": LaunchConfiguration("rviz")}.items(),
            ),
        ]
    )  # fmt: skip
