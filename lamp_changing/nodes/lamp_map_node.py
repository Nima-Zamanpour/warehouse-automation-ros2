#!/usr/bin/env python3
"""Looks for lamps in the 3D points and puts a numbered marker on the map for each one."""

import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rclpy
from isaacimi.ros_tools import spin, yaw_of
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import Int32
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from lamp_map import LampMap, beam_above, hangs  # noqa: E402
from lidar import find_lamp  # noqa: E402

TURNS = 15  # so many turns of the lidar make one picture
SHADE = 0.07  # m from the middle of the points to the middle of the lamp
NEAR = 7.0  # m, farther away a lamp has too few points
COLORS = {"maybe": (0.6, 0.6, 0.6, 0.6), "found": (1.0, 0.6, 0.0, 1.0), "done": (0.2, 0.9, 0.3, 1.0)}


class LampMapNode(Node):
    def __init__(self):
        super().__init__("lamp_map", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.lamps, self.turns, self.waiting = LampMap(), deque(maxlen=TURNS), deque(maxlen=10)
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.worker, self.search = ThreadPoolExecutor(1), None
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.markers = self.create_publisher(MarkerArray, "lamps", latched)
        self.create_subscription(PointCloud2, "points", self.on_points, 5)
        self.create_subscription(Int32, "lamp_done", self.on_done, 10)
        self.create_timer(0.05, self.work)

    def on_done(self, message):
        for lamp in self.lamps.sure:
            if lamp.number == message.data:
                lamp.state = "done"
        self.show()

    def on_points(self, message):
        self.waiting.append(message)

    def work(self):
        while self.waiting:
            stamp = Time.from_msg(self.waiting[0].header.stamp)
            try:
                t = self.buffer.lookup_transform("map", "lidar", stamp).transform
            except TransformException:
                break  # the SLAM has not placed it yet
            cloud = np.frombuffer(self.waiting.popleft().data, np.float32).reshape(-1, 4)
            cloud = cloud[np.hypot(cloud[:, 0], cloud[:, 1]) < NEAR].astype(float)
            a, eye = yaw_of(t.rotation), np.array([t.translation.x, t.translation.y, t.translation.z])
            turn = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
            self.turns.append((cloud[:, :3] @ turn.T + eye, cloud[:, 3] > 0.5, eye))
        if self.search and self.search.done():
            for new in self.lamps.picture(*self.search.result()):
                x, y, z = new.place
                self.get_logger().info(f"lamp {new.number} at x={x:.2f}, y={y:.2f}, height {z:.2f}")
            self.search = None
            self.show()
        if self.search is None and len(self.turns) == TURNS:
            self.search = self.worker.submit(self.find, list(self.turns))
            self.turns.clear()

    @staticmethod
    def find(turns):
        points, own, eyes = (np.concatenate([np.atleast_2d(t[k]) if k == 2 else t[k] for t in turns]) for k in range(3))
        eye, found = eyes.mean(0), []
        for _, *p in find_lamp(points[~own], points[own], eye, len(turns)):
            p = np.array(p)
            p[:2] += SHADE * (p - eye)[:2] / np.hypot(*(p - eye)[:2])  # it only sees the near side of the shade
            if all(np.linalg.norm(p - q) > 0.7 for q in found) and hangs(points[~own], p):
                found.append(p)
        return found, [beam_above(points[~own], p) for p in found], eye

    def show(self):
        out = MarkerArray()
        out.markers.append(Marker(action=Marker.DELETEALL))
        for k, lamp in enumerate(self.lamps.lamps):
            x, y, z = map(float, lamp.place)
            for kind, size, height in ((Marker.SPHERE, 0.45, z), (Marker.TEXT_VIEW_FACING, 0.8, z + 1.6)):
                if kind == Marker.TEXT_VIEW_FACING and not lamp.number:
                    continue
                m = Marker(ns="lamp" if kind == Marker.SPHERE else "number", id=k, type=kind)
                m.header.frame_id, m.text = "map", str(lamp.number)
                m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, height
                m.pose.orientation.w = 1.0
                m.scale.x = m.scale.y = m.scale.z = size
                m.color.r, m.color.g, m.color.b, m.color.a = COLORS[lamp.state]
                out.markers.append(m)
            if lamp.number and (hook := lamp.hook) is not None:  # here it is attached
                m = Marker(ns="hook", id=k, type=Marker.CUBE)
                m.header.frame_id = "map"
                m.pose.position.x, m.pose.position.y, m.pose.position.z = *map(float, hook), z + 1.0
                m.scale.x = m.scale.y = m.scale.z = 0.12
                m.color.g = m.color.a = 1.0
                out.markers.append(m)
        self.markers.publish(out)


if __name__ == "__main__":
    rclpy.init()
    try:
        spin(LampMapNode())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
