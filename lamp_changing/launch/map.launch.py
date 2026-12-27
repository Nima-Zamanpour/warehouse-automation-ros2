"""The robot maps an unknown dark garden and marks its lamps.   ros2 launch lamp_changing/launch/map.launch.py seed:=1"""

import sys
from pathlib import Path

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import LifecycleNode, Node

HERE = Path(__file__).resolve().parent.parent
CLOCK = {"use_sim_time": True}
PARKING = IfCondition(LaunchConfiguration("park"))
DRIVING = ["controller_server", "planner_server", "behavior_server", "bt_navigator"]


def generate_launch_description():
    params = str(HERE / "config" / "nav2.yaml")

    def program(name, *arguments):
        return ExecuteProcess(cmd=[sys.executable, str(HERE / "nodes" / name), *arguments], output="screen")

    def manager(name, nodes, condition=None):
        settings = [CLOCK, {"autostart": True, "node_names": nodes}]
        return Node(
            package="nav2_lifecycle_manager", executable="lifecycle_manager", name=name, parameters=settings,
            condition=condition,
        )  # fmt: skip

    def nav2(package, executable):
        return Node(package=package, executable=executable, name=executable, parameters=[params], output="screen")

    garden = [x for n in ("seed", "lamps", "speed") for x in ("-p", [f"{n}:=", LaunchConfiguration(n)])]
    return LaunchDescription(
        [
            DeclareLaunchArgument("seed", default_value="1", description="every number gives another garden"),
            DeclareLaunchArgument("lamps", default_value="4"),
            DeclareLaunchArgument("speed", default_value="1.0", description="2.0 is twice as fast as real"),
            DeclareLaunchArgument("rviz", default_value="false"),
            DeclareLaunchArgument("park", default_value="true", description="visit all lamps after exploring"),
            DeclareLaunchArgument("change", default_value="true", description="change the bulbs, or only park"),
            DeclareLaunchArgument("ply", default_value="", description="file for the 3D map, if you want to keep it"),
            program("garden_node.py", "--ros-args", *garden),
            LifecycleNode(
                package="slam_toolbox", executable="async_slam_toolbox_node", name="slam_toolbox", namespace="",
                parameters=[params], output="log",
            ),
            manager("lifecycle_manager_slam", ["slam_toolbox"]),
            nav2("nav2_controller", "controller_server"),
            nav2("nav2_planner", "planner_server"),
            nav2("nav2_behaviors", "behavior_server"),
            nav2("nav2_bt_navigator", "bt_navigator"),
            Node(
                package="opennav_docking", executable="opennav_docking", name="docking_server", parameters=[params],
                output="screen", condition=PARKING,
            ),
            manager("lifecycle_manager_navigation", DRIVING),
            manager("lifecycle_manager_docking", ["docking_server"], PARKING),
            program("lamp_map_node.py"),
            program("explore_node.py"),
            ExecuteProcess(
                cmd=[sys.executable, str(HERE / "nodes" / "park_node.py"), "--ros-args", "-p", ["change:=", LaunchConfiguration("change")]],
                output="screen", condition=PARKING,
            ),
            program("map_3d_node.py", "--ros-args", "-p", ["ply:='", LaunchConfiguration("ply"), "'"]),
            Node(
                package="rviz2", executable="rviz2", arguments=["-d", str(HERE / "config" / "map.rviz")],
                parameters=[CLOCK], condition=IfCondition(LaunchConfiguration("rviz")),
            ),
        ]
    )  # fmt: skip
