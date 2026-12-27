#!/usr/bin/env python3
"""Drives through the unknown garden until it has seen everything from nearby. Nav2 does the driving."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from isaacimi.ros_tools import spin, yaw_of
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from search import ENOUGH, Search  # noqa: E402


class ExploreNode(Node):
    def __init__(self):
        super().__init__("explore", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.search = Search(np.random.default_rng(0))
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        self.nav = ActionClient(self, NavigateToPose, "navigate_to_pose")
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.state = self.create_publisher(String, "exploring", latched)
        self.create_subscription(OccupancyGrid, "map", self.on_map, latched)
        self.create_subscription(OccupancyGrid, "global_costmap/costmap", self.on_costs, latched)
        self.goal = self.drive = self.thinking = None
        self.asked = 0  # counts the goals, so that an answer to an old one is ignored
        self.failed = self.nothing = 0
        self.worker, self.newest, self.costs = ThreadPoolExecutor(1), None, None
        self.create_timer(0.5, self.work)
        self.done = False

    @staticmethod
    def grid(message):
        i = message.info
        cells = np.array(message.data, np.int8).reshape(i.height, i.width)
        return cells, i.resolution, np.array([i.origin.position.x, i.origin.position.y])

    def on_map(self, message):
        self.newest = self.grid(message)

    def on_costs(self, message):
        self.costs = self.grid(message)

    def where(self):
        t = self.buffer.lookup_transform("map", "base_link", Time()).transform
        return np.array([t.translation.x, t.translation.y, yaw_of(t.rotation)])

    def think(self, p, goal):
        """runs beside the rest, as it takes up to a second"""
        self.search.update(*self.newest)
        self.search.update_high(*self.costs)
        self.search.look(p)
        if goal is not None and self.search.gain(goal) > ENOUGH / 2:
            return "go on"
        return self.search.next(p)

    def work(self):
        if self.done or self.newest is None or self.costs is None or not self.nav.server_is_ready():
            return
        try:
            p = self.where()
        except TransformException:
            return
        if self.thinking is None:
            self.thinking = self.worker.submit(self.think, p[:2], self.goal), self.asked
            return
        job, asked = self.thinking
        if not job.done():
            return
        self.thinking, answer = None, job.result()
        if asked != self.asked or answer == "go on":
            return
        if answer is not None:
            self.nothing = 0
            self.go(answer[1], p, answer[0])
        elif self.goal is None:
            self.nothing += 1  # the map may still grow a little
            if self.nothing >= 6:
                self.finish()

    def go(self, to, p, new):
        self.get_logger().info(f"going to x={to[0]:.1f}, y={to[1]:.1f} for {new:.0f} m^2 of new ground")
        g = NavigateToPose.Goal()
        g.pose.header.frame_id = "map"
        g.pose.pose.position.x, g.pose.pose.position.y = map(float, to)
        a = np.arctan2(*(to - p[:2])[::-1])
        g.pose.pose.orientation.w, g.pose.pose.orientation.z = float(np.cos(a / 2)), float(np.sin(a / 2))
        self.asked += 1
        self.goal, k = to, self.asked
        self.nav.send_goal_async(g).add_done_callback(lambda f: self.on_answer(f.result(), k))

    def on_answer(self, handle, k):
        if not handle.accepted:
            return self.over(k, False)
        handle.get_result_async().add_done_callback(
            lambda f: self.over(k, f.result().status == GoalStatus.STATUS_SUCCEEDED)
        )

    def over(self, k, good):
        if k != self.asked:
            return  # there is a newer goal
        if not good:
            self.failed += 1
            self.search.bad.append(self.goal)
            self.get_logger().warn("could not get there")
        self.asked += 1
        self.goal = None

    def finish(self):
        self.done = True
        self.get_logger().info("seen everything")
        self.state.publish(String(data=f"done, {self.failed} places not reached"))


if __name__ == "__main__":
    rclpy.init()
    try:
        spin(ExploreNode())
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
