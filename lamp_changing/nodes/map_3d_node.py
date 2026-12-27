#!/usr/bin/env python3
"""Collects the lidar points in small cubes, which gives a 3D map of the garden. With `ply` it also saves it to a file.

It uses the positions of the 2D SLAM. Points stay where they are when the SLAM corrects an old position later."""

from collections import deque

import numpy as np
import rclpy
from isaacimi.ros_tools import spin, yaw_of
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

CUBE = 0.08  # m
LOW = np.array([-30.0, -30.0, 0.1])  # m, from here the grid reaches. The ground is left out, the 2D map shows it
SHAPE = (750, 750, 40)
FAR = 12.0  # m
OFTEN = 3  # a cube counts once this many turns of the lidar have hit it


class Map3dNode(Node):
    def __init__(self):
        super().__init__("map_3d", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.ply = self.declare_parameter("ply", "").value
        self.hits, self.waiting = np.zeros(SHAPE, np.uint8), deque(maxlen=10)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(PointCloud2, "map_3d", latched)
        self.create_subscription(PointCloud2, "points", self.on_points, 5)
        self.create_subscription(String, "exploring", self.on_done, latched)
        self.create_timer(0.05, self.work)
        self.create_timer(2.0, self.show)

    def on_points(self, message):
        self.waiting.append(message)

    def work(self):
        while self.waiting:
            try:
                stamp = Time.from_msg(self.waiting[0].header.stamp)
                t = self.buffer.lookup_transform("map", "lidar", stamp).transform
            except TransformException:
                return  # the SLAM has not placed it yet
            p = np.frombuffer(self.waiting.popleft().data, np.float32).reshape(-1, 4)
            p = p[(p[:, 3] < 0.5) & (np.hypot(p[:, 0], p[:, 1]) < FAR), :3]  # without the robot itself
            c, s = np.cos(yaw_of(t.rotation)), np.sin(yaw_of(t.rotation))
            p = p @ np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
            p += [t.translation.x, t.translation.y, t.translation.z]
            k = np.floor((p - LOW) / CUBE).astype(int)
            k = np.unique(k[((k >= 0) & (k < SHAPE)).all(1)], axis=0)
            i = tuple(k.T)
            self.hits[i] = np.minimum(self.hits[i], 254) + 1

    def cubes(self):
        return (np.argwhere(self.hits >= OFTEN) * CUBE + LOW + CUBE / 2).astype(np.float32)

    def show(self):
        p = self.cubes()
        m = PointCloud2(height=1, width=len(p), point_step=12, row_step=12 * len(p), is_dense=True)
        m.header.frame_id, m.header.stamp = "map", self.get_clock().now().to_msg()
        m.fields = [PointField(name=n, offset=4 * i, datatype=7, count=1) for i, n in enumerate("xyz")]
        m.data = p.tobytes()
        self.publisher.publish(m)

    def on_done(self, _):
        p = self.cubes()
        self.get_logger().info(f"3D map with {len(p)} cubes")
        if self.ply:
            head = f"ply\nformat ascii 1.0\nelement vertex {len(p)}\n"
            head += "".join(f"property float {n}\n" for n in "xyz") + "end_header"
            np.savetxt(self.ply, p, "%.2f", header=head, comments="")


if __name__ == "__main__":
    rclpy.init()
    try:
        spin(Map3dNode())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
