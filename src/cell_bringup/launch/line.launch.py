"""One sorting line of the factory: bin arm, conveyor and sorting arm, all in the namespace of the line.

    ros2 launch cell_bringup line.launch.py line:=line1 x:=2.5 y:=4.0 [two_arms:=true]

Every line has its own TF tree, /line1/tf. So all lines can use the same names for their parts.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace, SetRemap
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    line = LaunchConfiguration("line")
    return LaunchDescription(
        [
            DeclareLaunchArgument("line"),
            DeclareLaunchArgument("x", description="foot of the bin arm in the map"),
            DeclareLaunchArgument("y"),
            DeclareLaunchArgument("two_arms", default_value="false", description="a second sorting arm"),
            GroupAction(
                [
                    PushRosNamespace(line),
                    SetRemap("/tf", ["/", line, "/tf"]),
                    SetRemap("/tf_static", ["/", line, "/tf_static"]),
                    IncludeLaunchDescription([FindPackageShare("bin_handling"), "/launch/bin_arm.launch.py"]),
                    IncludeLaunchDescription(
                        [FindPackageShare("conveyor_control"), "/launch/conveyor.launch.py"],
                        launch_arguments={"outlet": "true"}.items(),
                    ),
                    IncludeLaunchDescription([FindPackageShare("cube_sorting"), "/launch/sorter.launch.py"]),
                    # Connects the line with the map of the mobile robots
                    Node(
                        package="tf2_ros", executable="static_transform_publisher", name="arm_in_map",
                        arguments=[
                            "--x", LaunchConfiguration("x"), "--y", LaunchConfiguration("y"),
                            "--frame-id", "map", "--child-frame-id", "world",
                        ],
                    ),
                ]
            ),
            GroupAction(  # outside of the group above, as it has a TF tree of its own
                [
                    PushRosNamespace(line),
                    IncludeLaunchDescription([FindPackageShare("cube_sorting"), "/launch/second_sorter.launch.py"]),
                ],
                condition=IfCondition(LaunchConfiguration("two_arms")),
            ),
        ]
    )  # fmt: skip
