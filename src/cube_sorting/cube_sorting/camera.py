"""Gets pictures from a camera that takes them on request."""

import numpy as np
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.task import Future
from sensor_msgs.msg import CameraInfo, Image
from std_srvs.srv import Trigger


class Camera:
    def __init__(self, node: Node, name: str) -> None:
        """``name`` is the namespace of the camera."""
        self.node, self.group = node, ReentrantCallbackGroup()
        self.pictures, self.complete = {}, Future()
        for topic, message_type in {"color": Image, "depth": Image, "camera_info": CameraInfo}.items():
            node.create_subscription(
                message_type, f"{name}/{topic}", lambda message, topic=topic: self._on_picture(topic, message), 1,
                callback_group=self.group,
            )  # fmt: skip
        self.client = node.create_client(Trigger, f"{name}/capture", callback_group=self.group)

    def _on_picture(self, topic: str, message) -> None:
        self.pictures[topic] = message
        stamps = [(m.header.stamp.sec, m.header.stamp.nanosec) for m in self.pictures.values()]
        if len(stamps) == 3 and len(set(stamps)) == 1 and not self.complete.done():
            self.complete.set_result(True)

    async def take_picture(self):
        """New pictures as (colour, depth, camera matrix, header), or None if the camera does not answer."""
        self.pictures, self.complete = {}, Future()
        complete = self.complete
        timer = self.node.create_timer(
            5.0, lambda: complete.done() or complete.set_result(False), callback_group=self.group
        )
        self.client.call_async(Trigger.Request())
        try:
            if not await complete:
                return None
        finally:
            self.node.destroy_timer(timer)
        color, depth = _to_array(self.pictures["color"]), _to_array(self.pictures["depth"])
        matrix = np.array(self.pictures["camera_info"].k).reshape(3, 3)
        return color, depth, matrix, self.pictures["color"].header


def _to_array(image: Image) -> np.ndarray:
    kind, channels = {"rgb8": (np.uint8, (3,)), "32FC1": (np.float32, ())}[image.encoding]
    return np.frombuffer(image.data, dtype=kind).reshape(image.height, image.width, *channels)
