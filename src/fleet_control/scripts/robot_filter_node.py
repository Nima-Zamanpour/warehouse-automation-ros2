#!/usr/bin/env python3
"""Hides the other mobile robots from the SLAM of one robot.

SLAM takes everything for a wall that will always be there. Another robot that drove ahead would stay in the map, and could
block the road. Nav2 still gets the scan with the other robots, to stop in front of them.

    robot_filter_node.py --robot amr1          # scan_filtered -> scan_static
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from fleet_control.roads import Roads
from fleet_control.robot_filter import hide
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import LaserScan
from tf2_ros import Buffer, TransformException, TransformListener

from isaacimi.ros_tools import spin, yaw_of


class RobotFilter(Node):
    def __init__(self, robot: str) -> None:
        clock = Parameter("use_sim_time", Parameter.Type.BOOL, True)
        super().__init__("robot_filter", namespace=robot, parameter_overrides=[clock])
        roads = Roads.load(Path(get_package_share_directory("fleet_control")) / "config" / "warehouse.yaml")
        self.robot = robot
        self.homes = {name: np.array(home.pose[:2]) for name, home in roads.homes.items() if name != robot}
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.publisher = self.create_publisher(LaserScan, "scan_static", 10)
        self.create_subscription(LaserScan, "scan_filtered", self.on_scan, qos_profile_sensor_data)

    def look_up(self, target: str, source: str) -> np.ndarray | None:
        try:
            found = self.buffer.lookup_transform(target, source, Time()).transform
        except TransformException:
            return None
        return np.array([found.translation.x, found.translation.y, yaw_of(found.rotation)])

    def on_scan(self, message: LaserScan) -> None:
        # The map begins in the coordinates of the odometry, so that is good enough before SLAM has started
        lidar = self.look_up("map", message.header.frame_id)
        if lidar is None:
            lidar = self.look_up(f"{self.robot}/odom", message.header.frame_id)
        if lidar is None:
            return
        others = []
        for name, home in self.homes.items():
            pose = self.look_up("map", f"{name}/base_link")
            others.append(home if pose is None else pose[:2])
        ranges = np.array(message.ranges)
        angles = message.angle_min + message.angle_increment * np.arange(len(ranges))
        message.ranges = hide(ranges, angles, lidar, others).tolist()
        self.publisher.publish(message)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hide the other robots from SLAM")
    parser.add_argument("--robot", required=True)
    arguments = parser.parse_args(rclpy.utilities.remove_ros_args(sys.argv)[1:])
    rclpy.init()
    try:
        spin(RobotFilter(arguments.robot))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
