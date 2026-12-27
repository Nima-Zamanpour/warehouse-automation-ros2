"""Explores a garden, then parks at every lamp. Where does the robot really stand?   test_park.py SEED [SECONDS] [FILE]

Writes one line per lamp: how far the lamp is ahead and to the left of the robot, where the pole is, and the height."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from std_msgs.msg import String
from test_map import HERE, Watch


class ParkWatch(Watch):
    def __init__(self):
        super().__init__()
        self.parked, self.ready, self.said = [], False, []
        self.create_subscription(String, "parking", self.on_parking, 10)

    def on_parking(self, message):
        self.said.append(message.data)
        self.ready = message.data == "all lamps visited"
        if not message.data.endswith("parked"):
            return
        x, y, a = self.poses[-1][1]
        lamps = np.array([[float(v) for v in h.split(",")] for h in self.report.split("|")[2].split(";")])
        way = lamps[:, :2] - [x, y]
        k = np.hypot(*way.T).argmin()
        ahead, left = way[k] @ [np.cos(a), np.sin(a)], way[k] @ [-np.sin(a), np.cos(a)]
        pole = (lamps[k, 3] - a + np.pi) % (2 * np.pi) - np.pi
        self.parked.append([int(k), *(round(float(v), 3) for v in (ahead, left, pole, lamps[k, 2], a))])


if __name__ == "__main__":
    seed, seconds, file = (sys.argv[1:] + ["1", "500", "park.json"][len(sys.argv) - 1 :])[:3]
    log = open(Path(file).with_suffix(".log"), "w")
    command = ["ros2", "launch", str(HERE / "launch/map.launch.py"), f"seed:={seed}", "change:=false"]
    job = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
    rclpy.init()
    w, start = ParkWatch(), time.time()
    while time.time() - start < float(seconds) and not w.ready:
        rclpy.spin_once(w, timeout_sec=0.1)
    os.killpg(job.pid, signal.SIGKILL)
    closest, touched, _ = w.report.split("|")
    print(
        f"garden {seed}: explored {w.done}, parked at {len({p[0] for p in w.parked})} of 4 lamps in {w.now - w.first:.0f} s"
    )
    for k, ahead, left, pole, height, _ in w.parked:
        print(
            f"  lamp {100 * ahead:.0f} cm ahead, {100 * left:.0f} cm left, pole {np.degrees(pole):.0f} deg, {height:.2f} m high"
        )
    print("  " + "; ".join(s for s in w.said if not s.endswith(("parked", "best one", "visited"))))
    print(f"  touched {touched} things, came as close as {100 * float(closest):.0f} cm")
    Path(file).write_text(json.dumps(dict(seed=int(seed), parked=w.parked)))
    cv2.imwrite(str(Path(file).with_suffix(".png")), w.picture())
