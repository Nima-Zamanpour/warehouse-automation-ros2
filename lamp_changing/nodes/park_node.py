#!/usr/bin/env python3
"""When the garden is explored, visits all lamps: chooses a place on the map, drives there, docks below the lamp and lets the
arms change the bulb. If they cannot, it parks at another place."""

import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from isaacimi.ros_tools import yaw_of
from nav2_msgs.action import DockRobot, NavigateToPose, UndockRobot
from nav_msgs.msg import OccupancyGrid
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import Int32, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformListener
from visualization_msgs.msg import MarkerArray

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from park import Ground, places  # noqa: E402

LOOK = 2.0  # s in front of the lamp, so that the SLAM knows exactly where the robot stands


class ParkNode(Node):
    def __init__(self):
        super().__init__("park", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.change = self.declare_parameter("change", True).value  # or only park?
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.explored, self.map, self.costs, self.lamps = threading.Event(), None, None, {}
        self.create_subscription(String, "exploring", lambda _: self.explored.set(), latched)
        self.create_subscription(OccupancyGrid, "map", lambda m: setattr(self, "map", m), latched)
        self.create_subscription(OccupancyGrid, "global_costmap/costmap", lambda m: setattr(self, "costs", m), latched)
        self.create_subscription(MarkerArray, "lamps", self.on_lamps, latched)
        self.drive = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.dock, self.undock = (
            ActionClient(self, DockRobot, "dock_robot"),
            ActionClient(self, UndockRobot, "undock_robot"),
        )
        self.arms = self.create_client(Trigger, "change_bulb")
        self.state = self.create_publisher(String, "parking", 10)
        self.done = self.create_publisher(Int32, "lamp_done", 10)

    def on_lamps(self, message):
        numbers = {m.id: int(m.text) for m in message.markers if m.ns == "number"}
        self.lamps = {
            numbers[m.id]: np.array([m.pose.position.x, m.pose.position.y])
            for kind in ("lamp", "hook")  # better the hook, as the wind pushes the lamp to the side
            for m in message.markers
            if m.ns == kind and m.id in numbers
        }

    def say(self, text):
        self.get_logger().info(text)
        self.state.publish(String(data=text))

    def where(self):
        t = self.buffer.lookup_transform("map", "base_link", Time()).transform
        return np.array([t.translation.x, t.translation.y, yaw_of(t.rotation)])

    def wait(self, seconds):
        end = self.get_clock().now().nanoseconds + seconds * 1e9
        while self.get_clock().now().nanoseconds < end:
            time.sleep(0.05)

    def do(self, client, goal):
        """sends a goal and waits until it is done"""
        client.wait_for_server()
        over, good = threading.Event(), []

        def on_result(f):
            good.append(f.result().status == GoalStatus.STATUS_SUCCEEDED)
            over.set()

        def on_answer(f):
            f.result().get_result_async().add_done_callback(on_result) if f.result().accepted else over.set()

        client.send_goal_async(goal).add_done_callback(on_answer)
        over.wait()
        return bool(good and good[0])

    def change_bulb(self):
        """Returns "done" or what went wrong"""
        self.arms.wait_for_service()
        over = threading.Event()
        answer = self.arms.call_async(Trigger.Request())
        answer.add_done_callback(lambda _: over.set())
        over.wait()
        return answer.result().message

    @staticmethod
    def pose(p):
        m = PoseStamped()
        m.header.frame_id = "map"
        m.pose.position.x, m.pose.position.y = float(p[0]), float(p[1])
        m.pose.orientation.w, m.pose.orientation.z = float(np.cos(p[2] / 2)), float(np.sin(p[2] / 2))
        return m

    def ground(self):
        m, c = self.map, self.costs
        cells, costs = (np.array(x.data, np.int8).reshape(x.info.height, x.info.width) for x in (m, c))
        corner = [np.array([x.info.origin.position.x, x.info.origin.position.y]) for x in (m, c)]
        return Ground(cells, costs, m.info.resolution, *corner)

    def visit(self, n):
        """Returns "done" or what went wrong"""
        bad, why = [], "no place"
        for _ in range(4):
            found = places(self.ground(), self.lamps[n], self.where(), bad)
            if not found:
                break
            best = found[0]
            self.say(f"lamp {n}: {len(found)} places, driving to the best one")
            bad.append(best)
            if not self.do(self.drive, NavigateToPose.Goal(pose=self.pose(best.start))):
                self.say(f"lamp {n}: could not get there, trying another place")
                continue
            self.wait(LOOK)
            to = self.lamps[n] - self.where()[:2]  # the drive ended a little beside the plan
            a = np.arctan2(to[1], to[0])
            pose = np.array([*(self.lamps[n] - best.ahead * np.array([np.cos(a), np.sin(a)])), a])
            goal = DockRobot.Goal(use_dock_id=False, dock_pose=self.pose(pose), dock_type="lamp")
            goal.navigate_to_staging_pose = False
            if self.do(self.dock, goal):
                self.wait(1)
                self.say(f"lamp {n}: parked")
                why = self.change_bulb() if self.change else "done"
                if why.startswith("needs help"):  # it must not drive like this
                    return why
            else:
                why = "could not dock"
            self.do(self.undock, UndockRobot.Goal(dock_type="lamp"))
            if why in ("done", "no new bulbs left", "no lamp here"):
                return why
            self.say(f"lamp {n}: {why}, trying another place")
        return why

    def work(self):
        self.explored.wait()
        self.wait(2)
        left = set(self.lamps)
        while left:
            here = self.where()[:2]
            n = min(left, key=lambda k: np.hypot(*(self.lamps[k] - here)))
            left.remove(n)
            why = self.visit(n)
            self.say(f"lamp {n}: {why}")
            if why == "done":
                self.done.publish(Int32(data=n))
            if why.startswith("needs help"):
                break
        self.say("all lamps visited")


if __name__ == "__main__":
    rclpy.init()
    node, executor = ParkNode(), MultiThreadedExecutor(3)
    threading.Thread(target=node.work, daemon=True).start()
    try:
        rclpy.spin(node, executor)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
