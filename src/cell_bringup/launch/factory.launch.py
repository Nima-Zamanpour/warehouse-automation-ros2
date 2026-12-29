"""The whole factory in one simulation: two mobile robots, two sorting lines, the conveyor network and the storing arm.

    ros2 launch cell_bringup factory.launch.py [arms:=false] [headless:=true] [speed:=1] [seed:=1] [two_arms:=true]

With two_arms, a second arm helps to sort on line 1. There, each bin has ten cubes, most of them in one colour.
"""

import os
import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import (
    DeclareLaunchArgument, ExecuteProcess, GroupAction, IncludeLaunchDescription, RegisterEventHandler, Shutdown,
)  # fmt: skip
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import IfElseSubstitution, LaunchConfiguration
from launch_ros.substitutions import FindPackageShare

WORKSPACE = Path(os.environ.get("CELL_WORKSPACE", "/ws"))
SCENE = "/tmp/cell/factory"
LINES = {"line1": ("2.5", "4.0"), "line2": ("6.3", "4.0")}  # foot of the bin arm, as in make_factory_scene.py


def generate_launch_description():
    arms, two_arms = LaunchConfiguration("arms"), LaunchConfiguration("two_arms")
    make_scene = ExecuteProcess(
        cmd=[
            sys.executable, str(WORKSPACE / "src" / "cell_description" / "scripts" / "make_factory_scene.py"), SCENE,
            "--seed", LaunchConfiguration("seed"), "--arms", arms,
            "--two-arms", IfElseSubstitution(two_arms, "line1", ""),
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
            DeclareLaunchArgument("arms", default_value="true", choices=["true", "false"]),
            DeclareLaunchArgument("two_arms", default_value="false", choices=["true", "false"]),
            make_scene,
            RegisterEventHandler(OnProcessExit(target_action=make_scene, on_exit=start_simulation)),
            IncludeLaunchDescription(
                [FindPackageShare("fleet_control"), "/launch/fleet.launch.py"],
                launch_arguments={"shelves": IfElseSubstitution(arms, "stock1 stock2 storing", "stock1 stock2")}.items(),
            ),
            GroupAction(
                [
                    IncludeLaunchDescription([FindPackageShare("conveyor_control"), "/launch/network.launch.py"]),
                    IncludeLaunchDescription([FindPackageShare("cell_bringup"), "/launch/storing.launch.py"]),
                    *(
                        IncludeLaunchDescription(
                            [FindPackageShare("cell_bringup"), "/launch/line.launch.py"],
                            launch_arguments={
                                "line": line, "x": x, "y": y, "two_arms": two_arms if line == "line1" else "false",
                            }.items(),
                        )
                        for line, (x, y) in LINES.items()
                    ),
                ],
                condition=IfCondition(arms),
            ),
        ]
    )
