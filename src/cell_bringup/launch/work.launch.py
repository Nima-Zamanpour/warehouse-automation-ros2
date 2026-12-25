"""Starts the work in the factory: the behavior trees of both lines and of the storing arm. The factory must be running.

    ros2 launch cell_bringup work.launch.py [line_slots:="top_left;top_right"] [store_slots:=...] [full:="full1"]

Both lines empty their shelf. The storing arm puts all twelve bins into two other shelves, which the mobile robots then
bring to the other side of the warehouse.
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, IncludeLaunchDescription
from launch.substitutions import LaunchConfiguration as value
from launch_ros.substitutions import FindPackageShare

ALL = "top_left;top_right;middle_left;middle_right;bottom_left;bottom_right"
TREES = [
    {"tree": "Line", "line": "line1", "source": "stock1", "next": "storing", "slots": value("line_slots")},
    {"tree": "Line", "line": "line2", "source": "stock2", "next": value("line2_next"), "slots": value("line_slots")},
    {"tree": "Store", "line": "storing", "goals": value("full"), "slots": value("store_slots")},
]


def generate_launch_description():
    return LaunchDescription(
        [
            DeclareLaunchArgument("line_slots", default_value=ALL, description="the bins that each line takes"),
            DeclareLaunchArgument("store_slots", default_value=ALL, description="how each empty shelf is filled"),
            DeclareLaunchArgument("line2_next", default_value="storing", description="for the empty shelf of line 2"),
            DeclareLaunchArgument("full", default_value="full1;full2", description="places for the full shelves"),
            *(
                GroupAction(
                    [
                        IncludeLaunchDescription(
                            [FindPackageShare("cell_behavior"), "/launch/cell_behavior.launch.py"],
                            launch_arguments=arguments.items(),
                        )
                    ]
                )
                for arguments in TREES
            ),
        ]
    )
