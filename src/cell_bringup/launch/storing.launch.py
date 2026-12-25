"""The storing arm of the factory, and the two cameras above it. Everything is in the namespace "storing".

    ros2 launch cell_bringup storing.launch.py
"""

from launch import LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription
from launch_ros.actions import Node, PushRosNamespace, SetRemap
from launch_ros.substitutions import FindPackageShare

# In the map, as in make_factory_scene.py. The arm looks along -y, and the lanes end behind it.
ARM = ("-5.0", "10.65", "-1.5708")
CAMERAS = {"shelf_camera": [-5.0, 9.17, 2.90], "lane_camera": [-5.0, 11.60, 2.90]}
LAST_BINS = {"lane.blue": [-4.35, 11.586], "lane.green": [-5.0, 11.586], "lane.yellow": [-5.65, 11.586]}


def generate_launch_description():
    return LaunchDescription(
        [
            GroupAction(
                [
                    PushRosNamespace("storing"),
                    SetRemap("/tf", "/storing/tf"),
                    SetRemap("/tf_static", "/storing/tf_static"),
                    IncludeLaunchDescription(
                        [FindPackageShare("bin_handling"), "/launch/bin_arm.launch.py"],
                        launch_arguments={"settings": "storing.yaml"}.items(),
                    ),
                    Node(
                        package="bin_handling", executable="top_view_node.py", output="screen",
                        parameters=[{"use_sim_time": True, **CAMERAS, **LAST_BINS}],
                    ),
                    Node(
                        package="tf2_ros", executable="static_transform_publisher", name="arm_in_map",
                        arguments=[
                            "--x", ARM[0], "--y", ARM[1], "--yaw", ARM[2], "--frame-id", "map", "--child-frame-id", "world",
                        ],
                    ),
                ]
            ),
        ]
    )  # fmt: skip
