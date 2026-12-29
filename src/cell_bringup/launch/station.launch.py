"""Both arms and the conveyor in the simulator, with a shelf that has already been delivered.

    ros2 launch cell_bringup station.launch.py [headless:=true] [rviz:=true] [speed:=1] [seed:=1] [two_arms:=true]

The seed decides where the cubes lie, and which colours they have. With two_arms, a second arm
helps to sort, and each bin has ten cubes, most of them in one colour.
"""

import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription, RegisterEventHandler, Shutdown
from launch.conditions import IfCondition, UnlessCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import IfElseSubstitution, LaunchConfiguration
from launch_ros.substitutions import FindPackageShare

WORKSPACE = Path(os.environ.get("CELL_WORKSPACE", "/ws"))
DESCRIPTION = WORKSPACE / "src" / "cell_description"
SHELF = "/tmp/cell/shelf.usda"  # as in the scenes
TWO_ARMS = "/tmp/cell/station_two_arms.yaml"


def generate_launch_description():
    two_arms = LaunchConfiguration("two_arms")
    make_shelf = ExecuteProcess(
        cmd=[
            sys.executable, str(DESCRIPTION / "scripts" / "make_shelf.py"), SHELF, "--seed", LaunchConfiguration("seed"),
            "--shelves", LaunchConfiguration("shelves"),
        ],
        output="screen",
        condition=UnlessCondition(two_arms),
    )  # fmt: skip
    make_station = ExecuteProcess(
        cmd=[
            sys.executable, str(DESCRIPTION / "scripts" / "make_station_scene.py"), TWO_ARMS,
            "--seed", LaunchConfiguration("seed"),
        ],
        output="screen",
        condition=IfCondition(two_arms),
    )  # fmt: skip
    simulation = ExecuteProcess(
        cmd=[
            sys.executable, "-m", "isaacimi.cli", "sim", "run",
            IfElseSubstitution(two_arms, TWO_ARMS, LaunchConfiguration("blueprint")),
            "--backend", "mujoco", "--speed", LaunchConfiguration("speed"),
            IfElseSubstitution(LaunchConfiguration("headless"), "--headless", "--gui"),
        ],
        additional_env={"MUJOCO_GL": "egl"},  # for the pictures of the camera
        output="screen",
        on_exit=Shutdown(),
    )  # fmt: skip

    def start_simulation(event, context):
        return simulation if event.returncode == 0 else Shutdown(reason="The shelf could not be written")

    return LaunchDescription(
        [
            DeclareLaunchArgument("headless", default_value="false"),
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("speed", default_value="1"),
            DeclareLaunchArgument("seed", default_value="1"),
            DeclareLaunchArgument("blueprint", default_value=str(DESCRIPTION / "scenes" / "station.yaml")),
            DeclareLaunchArgument("shelves", default_value="one"),
            DeclareLaunchArgument("two_arms", default_value="false"),
            make_shelf,
            make_station,
            RegisterEventHandler(OnProcessExit(target_action=make_station, on_exit=start_simulation)),
            RegisterEventHandler(OnProcessExit(target_action=make_shelf, on_exit=start_simulation)),
            IncludeLaunchDescription(
                [FindPackageShare("bin_handling"), "/launch/bin_arm.launch.py"],
                launch_arguments={"rviz": LaunchConfiguration("rviz")}.items(),
            ),
            IncludeLaunchDescription([FindPackageShare("conveyor_control"), "/launch/conveyor.launch.py"]),
            IncludeLaunchDescription([FindPackageShare("cube_sorting"), "/launch/sorter.launch.py"]),
            IncludeLaunchDescription(
                [FindPackageShare("cube_sorting"), "/launch/second_sorter.launch.py"], condition=IfCondition(two_arms)
            ),
        ]
    )
