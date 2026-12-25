#!/usr/bin/env python3
"""Offers the actions find_bin and find_shelf: two cameras look down on the ends of the lanes and on the shelf."""

import math

import numpy as np
import rclpy
from bin_handling.top_view import BIN, SHELF, find_rectangle, points_in_camera
from cell_interfaces.action import FindBin, FindShelf
from cell_interfaces.msg import ErrorCode, NetworkState
from cube_sorting.camera import Camera
from geometry_msgs.msg import PoseStamped
from rclpy.action import ActionServer
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.task import Future

BELT, RIM = 0.75, 0.95  # m, heights of a belt, and of the rim of a bin on it
SHELF_RIM = 1.49  # m
STANDS_STILL = 0.003  # m between two pictures
AWAY_FROM_ARM = math.pi / 2  # the direction of x of a bin in the lanes, in the map


class TopView(Node):
    def __init__(self) -> None:
        super().__init__("top_view")
        # x, y and height of the cameras in the map. Their x axis points along x of the map, and z points down.
        cameras = "lane_camera", "shelf_camera"
        self.places = {name: np.array(self.declare_parameter(name, [0.0, 0.0, 0.0]).value) for name in cameras}
        # x and y of the last bin in each lane
        names = self.declare_parameter("lanes", ["blue", "green", "yellow"]).value
        self.lanes = {name: self.declare_parameter(f"lane.{name}", [0.0, 0.0]).value for name in names}
        self.cameras = {name: Camera(self, name) for name in self.places}
        self.waiting_since, self.state = {}, None  # lanes with a bin at their end
        group = ReentrantCallbackGroup()
        self.create_subscription(NetworkState, "/network/state", self.on_state, 10, callback_group=group)
        self.group = group
        self.servers = [
            ActionServer(self, FindBin, "find_bin", self.find_bin, callback_group=group),
            ActionServer(self, FindShelf, "find_shelf", self.find_shelf, callback_group=group),
        ]
        self.get_logger().info("Ready to look for bins and shelves")

    @property
    def now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def on_state(self, message: NetworkState) -> None:
        for zone, state in zip(message.zones, message.states):
            lane = zone.removesuffix("_d")
            if lane == zone or lane not in self.lanes:
                continue
            if state == NetworkState.OCCUPIED:
                self.waiting_since.setdefault(lane, self.now)
            else:
                self.waiting_since.pop(lane, None)

    async def pause(self, seconds: float) -> None:
        done = Future()
        timer = self.create_timer(seconds, lambda: done.done() or done.set_result(None), callback_group=self.group)
        await done
        self.destroy_timer(timer)

    async def look(self, camera: str) -> np.ndarray | None:
        """What the camera sees, as points in the map."""
        picture = await self.cameras[camera].take_picture()
        if picture is None:
            return None
        points = points_in_camera(picture[1].astype(float), picture[2])
        return self.places[camera] + points * (1, -1, -1)

    async def find_bin(self, goal):
        result, start = FindBin.Result(), self.now
        before = {}  # what the last picture has shown, by lane
        while True:
            # The bin that has waited for the longest time comes first
            for lane in sorted(self.waiting_since, key=self.waiting_since.get):
                points = await self.look("lane_camera")
                if points is None:
                    return self.fail(goal, result, ErrorCode.NO_PICTURE, "The camera does not answer")
                expected = (*self.lanes[lane], AWAY_FROM_ARM)
                found = find_rectangle(points, expected, BIN, (RIM - 0.03, RIM + 0.03), reach=0.06)
                # A bin that has just arrived can still be rolling. So two pictures in a row have to agree.
                last, before[lane] = before.get(lane), found
                if found and last and math.dist(found[:2], last[:2]) < STANDS_STILL:
                    self.log(f"{lane} bin", found, expected)
                    result.bin, result.color = self.to_message(found, BELT), lane
                    goal.succeed()
                    return result
            if self.now - start > goal.request.patience:
                return self.fail(goal, result, ErrorCode.NO_BIN, "No bin has arrived")
            await self.pause(0.3)

    async def find_shelf(self, goal):
        result = FindShelf.Result()
        points = await self.look("shelf_camera")
        if points is None:
            return self.fail(goal, result, ErrorCode.NO_PICTURE, "The camera does not answer")
        pose = goal.request.expected.pose
        yaw = 2 * math.atan2(pose.orientation.z, pose.orientation.w)
        expected = pose.position.x, pose.position.y, yaw
        found = find_rectangle(points, expected, SHELF, (SHELF_RIM - 0.05, SHELF_RIM + 0.04), reach=0.08)
        if found is None:
            return self.fail(goal, result, ErrorCode.NO_SHELF, "There is no shelf")
        self.log("shelf", found, expected)
        result.shelf = self.to_message(found, 0.0)
        goal.succeed()
        return result

    def log(self, name: str, found, expected) -> None:
        x, y, yaw = (1000 * (a - b) for a, b in zip(found, expected))
        self.get_logger().info(
            f"Found the {name} at x={found[0]:.3f}, y={found[1]:.3f}: {x:.0f} mm, {y:.0f} mm and {yaw / 17.45:.1f} "
            "degrees from where it should be"
        )

    def to_message(self, found, height: float) -> PoseStamped:
        x, y, yaw = found
        message = PoseStamped()
        message.header.frame_id, message.header.stamp = "map", self.get_clock().now().to_msg()
        message.pose.position.x, message.pose.position.y, message.pose.position.z = x, y, height
        message.pose.orientation.z, message.pose.orientation.w = math.sin(yaw / 2), math.cos(yaw / 2)
        return message

    def fail(self, goal, result, error: int, message: str):
        result.error = ErrorCode(value=error, message=message)
        goal.abort()
        return result


def main() -> None:
    rclpy.init()
    executor = MultiThreadedExecutor(2)
    executor.add_node(TopView())
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
