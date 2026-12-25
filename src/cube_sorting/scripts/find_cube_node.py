#!/usr/bin/env python3
"""Offers the action find_cube: takes a picture of the bin at the sorting place, and says where to grip a cube."""

import rclpy
from cell_interfaces.action import FindCube
from cell_interfaces.msg import ErrorCode
from cube_sorting.camera import Camera
from cube_sorting.detector import color_of_bin, find_cubes
from rclpy.action import ActionServer
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node


class FindCubeNode(Node):
    def __init__(self) -> None:
        super().__init__("find_cube")
        self.camera = Camera(self, "conveyor")
        self.server = ActionServer(self, FindCube, "find_cube", self.find)
        self.get_logger().info("Ready to look for cubes")

    async def find(self, goal):
        result = FindCube.Result()
        picture = await self.camera.take_picture()
        if picture is None:
            result.error = ErrorCode(value=ErrorCode.NO_PICTURE, message="The camera does not answer")
            goal.abort()
            return result
        *images, header = picture
        cubes = find_cubes(*images)
        message = "The bin is empty"
        if goal.request.one_color and cubes:
            main = color_of_bin(*images)
            cubes = [cube for cube in cubes if cube.color != main]
            message = f"The bin has only {main} cubes"
        if not cubes:
            result.error = ErrorCode(value=ErrorCode.NO_CUBE, message=message)
            goal.abort()
            return result
        best = cubes[0]
        result.color = best.color
        result.cube.header = header
        position = result.cube.pose.position
        position.x, position.y, position.z = map(float, best.position)
        self.get_logger().info(f"Found a {best.color} cube (score {best.score:.2f})")
        goal.succeed()
        return result


def main() -> None:
    rclpy.init()
    try:
        rclpy.spin(FindCubeNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
