"""A second sorting arm, on the other side of the belt. It is the same arm as the first one, turned by 180 degrees.

Seen from its own foot, everything is at the same place as for the first arm. It also has the same names for its parts,
so it needs a TF tree of its own: sorter2/tf.
"""

import math

from launch import LaunchDescription
from launch.actions import GroupAction, IncludeLaunchDescription
from launch_ros.actions import Node, SetRemap
from launch_ros.substitutions import FindPackageShare

NAME = "sorter2"
KEYS = ("x", "y", "z", "yaw", "pitch", "roll")
# From the foot of the bin arm: x, y, z, yaw, pitch, roll. As in the scenes and in conveyor.urdf.xacro.
FRAMES = {
    "sorter_foot": (0.55, 2.7, 0.0, math.pi, 0.0, 0.0),
    "sorting_camera": (0.0, 2.7, 2.1, math.pi / 2, 0.0, math.pi),
}


def generate_launch_description():
    return LaunchDescription(
        [
            GroupAction(
                [
                    SetRemap("/tf", "tf"),  # all nodes are in the namespace of the arm
                    SetRemap("/tf_static", "tf_static"),
                    IncludeLaunchDescription(
                        [FindPackageShare("arm_control"), "/launch/arm.launch.py"],
                        launch_arguments={
                            "name": "sorter",
                            "simulated": NAME,
                            "package": "cube_sorting",
                            "executable": "cube_sorting_node",
                            "settings": "second_station.yaml",
                            "namespace": NAME,
                            "rviz": "false",
                        }.items(),
                    ),
                    *(
                        Node(
                            package="tf2_ros", executable="static_transform_publisher", name=f"{frame}_in_world",
                            namespace=NAME,
                            arguments=[
                                *(text for key, value in zip(KEYS, pose) for text in (f"--{key}", str(value))),
                                "--frame-id", "world", "--child-frame-id", frame,
                            ],
                        )
                        for frame, pose in FRAMES.items()
                    ),
                ]
            ),
        ]
    )  # fmt: skip
