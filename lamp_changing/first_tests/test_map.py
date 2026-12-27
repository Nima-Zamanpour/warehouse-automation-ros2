"""Maps a garden and compares the result with the real one.   test_map.py SEED [SECONDS] [SPEED] [PICTURE]

Prints the lamps that it found and missed, how far off they are, how far the position was off, and all touches."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from isaacimi.ros_tools import yaw_of
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.time import Time
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from visualization_msgs.msg import MarkerArray

HERE = Path(__file__).resolve().parent.parent
SCALE = 40  # pixels per m
PALE, INK, ORANGE, GREEN, GRAY = (250, 250, 250), (60, 50, 40), (0, 140, 255), (80, 190, 60), (170, 170, 170)


class Watch(Node):
    def __init__(self):
        super().__init__("test_map", parameter_overrides=[Parameter("use_sim_time", value=True)])
        self.buffer = Buffer()
        self.listener = TransformListener(self.buffer, self)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.map = self.done = self.markers = self.report = self.first = None
        self.path, self.off, self.poses, self.now = [], [], [], 0.0
        self.create_subscription(OccupancyGrid, "map", lambda x: setattr(self, "map", x), latched)
        self.create_subscription(MarkerArray, "lamps", lambda x: setattr(self, "markers", x), latched)
        self.create_subscription(String, "exploring", lambda x: setattr(self, "done", x.data), latched)
        self.create_subscription(String, "truth/report", lambda x: setattr(self, "report", x.data), latched)
        self.create_subscription(PoseStamped, "truth/pose", self.on_truth, 5)

    def on_truth(self, message):
        self.now = Time.from_msg(message.header.stamp).nanoseconds * 1e-9
        self.first = self.first or self.now
        p = message.pose
        true = np.array([p.position.x, p.position.y, yaw_of(p.orientation)])
        if not self.path or np.hypot(*(true - self.path[-1])[:2]) > 0.1:
            self.path.append(true)
        self.poses.append((message.header.stamp, true))
        if len(self.poses) < 25:
            return
        stamp, true = self.poses.pop(0)  # half a second ago, as the SLAM needs a moment
        try:
            t = self.buffer.lookup_transform("map", "base_link", stamp).transform
        except TransformException:
            return
        turn = (yaw_of(t.rotation) - true[2] + np.pi) % (2 * np.pi) - np.pi
        self.off.append([np.hypot(t.translation.x - true[0], t.translation.y - true[1]), abs(turn)])

    def lamps(self):
        """number and place of all sure lamps, and the places of the others"""
        spheres = {m.id: m.pose.position for m in self.markers.markers if m.ns == "lamp"} if self.markers else {}
        numbers = {m.id: m.text for m in self.markers.markers if m.ns == "number"} if self.markers else {}
        sure = {numbers[k]: np.array([p.x, p.y]) for k, p in spheres.items() if k in numbers}
        return sure, [np.array([p.x, p.y]) for k, p in spheres.items() if k not in numbers]

    def picture(self):
        """the map from above, as the robot knows it"""
        i = self.map.info
        cells = np.array(self.map.data, np.int8).reshape(i.height, i.width)
        image = np.full((*cells.shape, 3), 215, np.uint8)
        image[(cells >= 0) & (cells < 50)], image[cells >= 50] = PALE, INK
        k = SCALE * i.resolution
        image = cv2.resize(image, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST)[::-1].copy()

        def at(p):
            x, y = (np.asarray(p)[:2] - [i.origin.position.x, i.origin.position.y]) * SCALE
            return round(x), round(len(image) - y)

        cv2.polylines(image, [np.array([at(p) for p in self.path])], False, (200, 150, 60), 2, cv2.LINE_AA)
        sure, others = self.lamps()
        for p in others:
            cv2.circle(image, at(p), 9, GRAY, -1, cv2.LINE_AA)
        for n, p in sure.items():
            cv2.circle(image, at(p), 17, ORANGE, -1, cv2.LINE_AA)
            cv2.putText(image, n, (at(p)[0] - 9, at(p)[1] + 9), 0, 0.85, (255, 255, 255), 2, cv2.LINE_AA)
        x, y, a = self.path[-1]
        nose = [[0.5, 0], [-0.4, 0.33], [-0.2, 0], [-0.4, -0.33]] @ np.array(
            [[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]]
        )
        cv2.fillPoly(image, [np.array([at(p) for p in nose + [x, y]])], (190, 90, 20), cv2.LINE_AA)
        return image


def result(w):
    closest, touched, hooks = w.report.split("|")
    hooks = np.array([[float(x) for x in h.split(",")[:2]] for h in hooks.split(";")])
    sure, others = w.lamps()
    miss = {n: np.linalg.norm(hooks - p, axis=1) for n, p in sure.items()}
    right = {int(v.argmin()) for v in miss.values() if v.min() < 0.5}
    off = np.array(w.off)
    print(f"exploring: {w.done}, {w.now - w.first:.0f} s, {0.1 * len(w.path):.0f} m")
    print(f"lamps: {len(right)} of {len(hooks)} found, {len(sure) - len(right)} wrong, {len(others)} unsure")
    print("off by", ", ".join(f"{100 * v.min():.0f}" for v in miss.values()), "cm")
    print(f"position on the map: {100 * off[:, 0].mean():.1f} cm off, up to {100 * off[:, 0].max():.0f} cm", end="")
    print(f" and {np.degrees(off[:, 1].max()):.1f} degrees")
    print(f"touched {touched} things, came as close as {100 * float(closest):.0f} cm")


if __name__ == "__main__":
    seed, seconds, speed, picture = (sys.argv[1:] + ["1", "600", "2.0", "map.png"][len(sys.argv) - 1 :])[:4]
    log = open(Path(picture).with_suffix(".log"), "w")
    command = ["ros2", "launch", str(HERE / "launch/map.launch.py"), f"seed:={seed}", f"speed:={speed}", "park:=false"]
    job = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
    rclpy.init()
    watch, start = Watch(), time.time()
    while time.time() - start < float(seconds) and not watch.done:
        rclpy.spin_once(watch, timeout_sec=0.1)
        if time.time() % 1 < 0.1 and "process has died" in Path(log.name).read_text():
            print("a program stopped, see", log.name)
            break
    if watch.report and watch.map and watch.off:
        result(watch)
        cv2.imwrite(picture, watch.picture())
    os.killpg(job.pid, signal.SIGINT)
    try:
        job.wait(10)
    except subprocess.TimeoutExpired:
        os.killpg(job.pid, signal.SIGKILL)
