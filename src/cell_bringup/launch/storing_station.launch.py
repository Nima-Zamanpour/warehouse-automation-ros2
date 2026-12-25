"""Only the storing arm, with an empty shelf and six bins that wait in the lanes. There is no mobile robot.

    ros2 launch cell_bringup storing_station.launch.py [headless:=true] [speed:=1] [seed:=1]
"""

import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import IfElseSubstitution, LaunchConfiguration
from launch_ros.substitutions import FindPackageShare

WORKSPACE = Path(os.environ.get("CELL_WORKSPACE", "/ws"))
SCENE = "/tmp/cell/storing"


def generate_launch_description():
    make_scene = ExecuteProcess(
        cmd=[
            sys.executable, str(WORKSPACE / "src" / "cell_description" / "scripts" / "make_storing_scene.py"), SCENE,
            "--seed", LaunchConfiguration("seed"), "--waiting",
            *os.environ.get("WAITING", "blue_d blue_c blue_b green_d green_c yellow_d").split(),
        ],
        output="screen",
    )  # fmt: skip
    simulation = ExecuteProcess(
        cmd=[
            sys.executable, "-m", "isaacimi.cli", "sim", "run", f"{SCENE}.yaml", "--backend", "mujoco",
            "--speed", LaunchConfiguration("speed"),
            IfElseSubstitution(LaunchConfiguration("headless"), "--headless", "--gui"),
        ],
        additional_env={"MUJOCO_GL": "egl"},  # for the pictures of the cameras
        output="screen",
        on_exit=Shutdown(),
    )  # fmt: skip

    def start_simulation(event, context):
        return simulation if event.returncode == 0 else Shutdown(reason="The scene could not be written")

    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="false"),
            DeclareLaunchArgument("speed", default_value="1"),
            DeclareLaunchArgument("seed", default_value="1"),
            make_scene,
            RegisterEventHandler(OnProcessExit(target_action=make_scene, on_exit=start_simulation)),
            IncludeLaunchDescription([FindPackageShare("conveyor_control"), "/launch/network.launch.py"]),
            IncludeLaunchDescription([FindPackageShare("cell_bringup"), "/launch/storing.launch.py"]),
        ]
    )
