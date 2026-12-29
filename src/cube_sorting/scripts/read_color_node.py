#!/usr/bin/env python3
"""Offers the service network/read_color: which colour do the cubes in the bin have that waits at the scan zone?"""

import rclpy
from cell_interfaces.msg import ErrorCode
from cell_interfaces.srv import ReadColor
from cube_sorting.camera import Camera
from cube_sorting.detector import color_of_bin
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

from isaacimi.ros_tools import spin


class ReadColorNode(Node):
    def __init__(self) -> None:
        super().__init__("read_color")
        self.camera = Camera(self, "network")
        self.create_service(ReadColor, "network/read_color", self.read)

    async def read(self, request, response):
        picture = await self.camera.take_picture()
        if picture is None:
            response.error = ErrorCode(value=ErrorCode.NO_PICTURE, message="The camera does not answer")
        else:
            response.color = color_of_bin(*picture[:3])
        return response


def main() -> None:
    rclpy.init()
    try:
        spin(ReadColorNode())
    except (KeyboardInterrupt, ExternalShutdownException):
        pass


if __name__ == "__main__":
    main()
