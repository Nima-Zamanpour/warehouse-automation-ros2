"""What the tests of the station and of the whole cell have in common."""

import subprocess
import time

import rclpy
from geometry_msgs.msg import PointStamped

# From the foot of the bin arm
BOXES = {"blue": (-0.55, 3.30), "green": (-1.00, 3.15), "yellow": (-0.55, 2.10)}
BOX_SIZE, BOX_FLOOR, BOX_RIM = 0.30, 0.56, 0.70
EXIT = 3.68  # y of the light barrier behind the sorting place
SORTING_Y = 2.7  # middle of a bin at the sorting place


class Truth:
    """Listens to the true positions in the simulation. The cell itself does not know them."""

    def __init__(self, arm_position=(0.0, 0.0)):
        self.arm_position = arm_position
        self.node = rclpy.create_node("truth")
        self.subscriptions = {}

    def positions(self, robot: str) -> dict:
        """The bins (bin_arm) or cubes (conveyor), as {name: (x, y, z)} from the foot of the bin arm."""
        prefix, found = f"/{robot}/true_position/", {}
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            for topic, _ in self.node.get_topic_names_and_types():
                name = topic.removeprefix(prefix)
                if topic.startswith(prefix) and topic not in self.subscriptions:
                    self.subscriptions[topic] = self.node.create_subscription(
                        PointStamped, topic, lambda message, topic=topic: self.latest.update({topic: message.point}), 1
                    )
            self.latest = {}
            end = time.monotonic() + 1.5
            while time.monotonic() < end:
                rclpy.spin_once(self.node, timeout_sec=0.1)
            topics = [topic for topic in self.subscriptions if topic.startswith(prefix)]
            if topics and all(topic in self.latest for topic in topics):
                for topic in topics:
                    name, point = topic.removeprefix(prefix), self.latest[topic]
                    found[name] = (point.x - self.arm_position[0], point.y - self.arm_position[1], point.z)
                return found
        raise TimeoutError(f"No positions from {prefix}")


def run_tree(tree: str, slots: list, timeout: float, *more: str) -> subprocess.CompletedProcess:
    command = [
        "ros2", "launch", "cell_behavior", "cell_behavior.launch.py", f"tree:={tree}", f"slots:={';'.join(slots)}", *more,
    ]  # fmt: skip
    return subprocess.run(command, capture_output=True, text=True, timeout=timeout)


def cubes_in(bin_position, cubes: dict) -> set:
    """Names of the cubes in a bin that stands in the shelf (its long side along x)."""
    x, y, z = bin_position
    return {n for n, c in cubes.items() if abs(c[0] - x) < 0.3 and abs(c[1] - y) < 0.2 and abs(c[2] - z) < 0.12}


def misplaced(cubes: dict, two_arms: bool = False) -> dict:
    """The cubes that are not in a box of their colour. The second arm has its own boxes, turned around the bin."""
    wrong = {}
    for name, (x, y, z) in cubes.items():
        box_x, box_y = BOXES[name.split("_")[0]]
        boxes = [(box_x, box_y), (-box_x, 2 * SORTING_Y - box_y)] if two_arms else [(box_x, box_y)]
        inside = any(max(abs(x - u), abs(y - v)) < BOX_SIZE / 2 for u, v in boxes) and BOX_FLOOR < z < BOX_RIM
        if not inside:
            wrong[name] = (round(x, 3), round(y, 3), round(z, 3))
    return wrong
