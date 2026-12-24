"""Controllers, MoveIt and the bin handling node of the arm. The simulation, or the real arm, must be started as well."""

from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, RegisterEventHandler, Shutdown
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    config = Path(get_package_share_directory("bin_handling")) / "config"
    urdf = Path(get_package_share_directory("cell_description")) / "urdf" / "bin_arm.urdf"
    clock = {"use_sim_time": True}
    description = {"robot_description": urdf.read_text()}
    semantic = {"robot_description_semantic": (config / "bin_arm.srdf").read_text()}
    moveit = yaml.safe_load((config / "moveit.yaml").read_text())
    kinematics = {"robot_description_kinematics": moveit["robot_description_kinematics"]}
    limits = {"robot_description_planning": moveit["robot_description_planning"]}

    spawner = Node(
        package="controller_manager",
        executable="spawner",
        # The controllers start with the clock of the simulation, which takes a while to load
        arguments=[
            "joint_state_broadcaster", "arm_controller", "--switch-timeout", "90", "--service-call-timeout", "90",
        ],
        parameters=[clock],
    )
    handling = Node(
        package="bin_handling",
        executable="bin_handling_node",
        parameters=[clock, description, semantic, kinematics, limits, str(config / "station.yaml")],
        output="screen",
    )

    def start_handling(event, context):
        return handling if event.returncode == 0 else Shutdown(reason="The controllers did not start")

    return LaunchDescription(
        [
            DeclareLaunchArgument("rviz", default_value="false"),
            Node(
                package="controller_manager",
                executable="ros2_control_node",
                parameters=[clock, description, str(config / "controllers.yaml")],
                output="screen",
            ),
            Node(package="robot_state_publisher", executable="robot_state_publisher", parameters=[clock, description]),
            Node(
                package="moveit_ros_move_group",
                executable="move_group",
                parameters=[clock, description, semantic, moveit],
                output="screen",
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                parameters=[clock, description, semantic, kinematics, limits],
                condition=IfCondition(LaunchConfiguration("rviz")),
            ),
            spawner,
            RegisterEventHandler(OnProcessExit(target_action=spawner, on_exit=start_handling)),
        ]
    )
