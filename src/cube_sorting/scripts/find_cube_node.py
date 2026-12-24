#!/usr/bin/env python3
"""Offers the action find_cube: takes a picture of the bin at the sorting place, and says where to grip a cube."""

import numpy as np
import rclpy
from cell_interfaces.action import FindCube
from cell_interfaces.msg import ErrorCode
from cube_sorting.detector import find_cubes
from rclpy.action import ActionServer
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.task import Future
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger


class FindCubeNode(Node):
    def __init__(self) -> None:
        super().__init__("find_cube")
        self.pictures, self.complete = {}, Future()
        for name, message_type in {"color": Image, "depth": Image, "camera_info": CameraInfo}.items():
            self.create_subscription(
                message_type, f"conveyor/{name}", lambda message, name=name: self.on_picture(name, message), 1
            )
        self.camera = self.create_client(Trigger, "conveyor/capture")
        self.server = ActionServer(self, FindCube, "find_cube", self.find)
        self.get_logger().info("Ready to look for cubes")

    def on_picture(self, name: str, message) -> None:
        self.pictures[name] = message
        stamps = [(m.header.stamp.sec, m.header.stamp.nanosec) for m in self.pictures.values()]
        if len(stamps) == 3 and len(set(stamps)) == 1 and not self.complete.done():
            self.complete.set_result(True)

    async def take_picture(self) -> bool:
        """Get new pictures from the camera."""
        self.pictures, self.complete = {}, Future()
        complete = self.complete
        timer = self.create_timer(5.0, lambda: complete.done() or complete.set_result(False))
        self.camera.call_async(Trigger.Request())
        try:
            return await complete
        finally:
            self.destroy_timer(timer)

    async def find(self, goal):
        result = FindCube.Result()
        if not await self.take_picture():
            result.error = ErrorCode(value=ErrorCode.NO_PICTURE, message="The camera does not answer")
            goal.abort()
            return result
        matrix = np.array(self.pictures["camera_info"].k).reshape(3, 3)
        cubes = find_cubes(to_array(self.pictures["color"]), to_array(self.pictures["depth"]), matrix)
        if not cubes:
            result.error = ErrorCode(value=ErrorCode.NO_CUBE, message="The bin is empty")
            goal.abort()
            return result
        best = cubes[0]
        result.color = best.color
        result.cube.header = self.pictures["color"].header
        position = result.cube.pose.position
        position.x, position.y, position.z = map(float, best.position)
        self.get_logger().info(f"Found a {best.color} cube (score {best.score:.2f})")
        goal.succeed()
        return result


def to_array(image: Image) -> np.ndarray:
    kind, channels = {"rgb8": (np.uint8, (3,)), "32FC1": (np.float32, ())}[image.encoding]
    return np.frombuffer(image.data, dtype=kind).reshape(image.height, image.width, *channels)


def main() -> None:
    rclpy.init()
    try:
        rclpy.spin(FindCubeNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
