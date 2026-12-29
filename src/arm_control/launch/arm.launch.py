"""Controllers, MoveIt and the action server of one arm. The simulation, or the real arm, must be started as well.

The package of the arm has these files in config/: <name>.srdf, controllers.yaml, moveit.yaml and station.yaml.
Several arms of one kind can run at the same time, each in its own namespace (PushRosNamespace).
"""

import re
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, RegisterEventHandler, Shutdown
from launch.event_handlers import OnProcessExit
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def start_arm(context):
    name, package, executable, namespace, rviz, simulated = (
        LaunchConfiguration(key).perform(context)
        for key in ("name", "package", "executable", "namespace", "rviz", "simulated")
    )
    config = Path(get_package_share_directory(package)) / "config"
    urdf = Path(get_package_share_directory("cell_description")) / "urdf" / f"{name}.urdf"
    clock = {"use_sim_time": True}
    # The name of a line, such as /line1, or nothing. The topics of the simulated arm are below it as well.
    line = context.launch_configurations.get("ros_namespace", "").rstrip("/")
    description = {
        "robot_description": re.sub(rf"(_topic\">)/{name}/", rf"\g<1>{line}/{simulated or name}/", urdf.read_text()),
    }
    semantic = {"robot_description_semantic": (config / f"{name}.srdf").read_text()}
    moveit = yaml.safe_load((config / "moveit.yaml").read_text())
    kinematics = {"robot_description_kinematics": moveit["robot_description_kinematics"]}
    limits = {"robot_description_planning": moveit["robot_description_planning"]}
    settings = str(config / LaunchConfiguration("settings").perform(context))  # can also change limits of the joints

    spawner = Node(
        package="controller_manager",
        executable="spawner",
        namespace=namespace,
        # The controllers start with the clock of the simulation, which takes a while to load
        arguments=[
            "joint_state_broadcaster", "arm_controller", "--switch-timeout", "90", "--service-call-timeout", "90",
        ],
        parameters=[clock],
    )
    # This one starts later, when the namespace and the remappings of the group around it are not known any more
    server = Node(
        package=package,
        executable=executable,
        namespace=f"{line}/{namespace}".rstrip("/"),
        remappings=list(context.launch_configurations.get("ros_remaps", [])),
        parameters=[clock, description, semantic, kinematics, limits, settings],
        output="screen",
    )

    def start_server(event, context):
        return server if event.returncode == 0 else Shutdown(reason=f"The controllers of {name} did not start")

    actions = [
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            namespace=namespace,
            parameters=[clock, description, str(config / "controllers.yaml")],
            output="screen",
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            namespace=namespace,
            parameters=[clock, description],
        ),
        Node(
            package="moveit_ros_move_group",
            executable="move_group",
            namespace=namespace,
            parameters=[clock, description, semantic, moveit, settings],
            output="screen",
        ),
        spawner,
        RegisterEventHandler(OnProcessExit(target_action=spawner, on_exit=start_server)),
    ]
    if rviz == "true":
        rviz_parameters = [clock, description, semantic, kinematics, limits, settings]
        actions.append(Node(package="rviz2", executable="rviz2", namespace=namespace, parameters=rviz_parameters))
    return actions


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("name", description="of the URDF file in cell_description"),
            DeclareLaunchArgument("package"),
            DeclareLaunchArgument("executable"),
            DeclareLaunchArgument("settings", default_value="station.yaml"),
            DeclareLaunchArgument("namespace", default_value=""),
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("simulated", default_value="", description="name in the scene, if not the one above"),
            OpaqueFunction(function=start_arm),
        ]
    )
