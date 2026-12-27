"""A whole night: explores a garden, parks at every lamp and changes its bulb.   test_night.py SEED [SECONDS] [FILE]

What the robot says is compared with what is really in the lamps."""

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import cv2
import rclpy
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String
from test_map import HERE
from test_park import ParkWatch


class NightWatch(ParkWatch):
    def __init__(self):
        super().__init__()
        self.truth = dict(jobs=[], missed_box=0)
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(String, "truth/bulbs", self.on_bulbs, latched)

    def on_bulbs(self, message):
        self.truth = json.loads(message.data)

    def on_parking(self, message):
        super().on_parking(message)
        print(f"  {self.now - self.first:.0f} s: {message.data}", flush=True)


if __name__ == "__main__":
    seed, seconds, file = (sys.argv[1:] + ["1", "1500", "night.json"][len(sys.argv) - 1 :])[:3]
    log = open(Path(file).with_suffix(".log"), "w")
    command = ["ros2", "launch", str(HERE / "launch/map.launch.py"), f"seed:={seed}", "speed:=3.0"]
    job = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
    rclpy.init()
    w, start = NightWatch(), time.time()
    while time.time() - start < float(seconds) and not w.ready:
        rclpy.spin_once(w, timeout_sec=0.1)
    os.killpg(job.pid, signal.SIGKILL)
    closest, touched, _ = w.report.split("|")
    jobs = w.truth["jobs"]
    good = {j["lamp"] for j in jobs if j["good"]}
    wrong = [j["lamp"] for j in jobs if (j["says"] == "done") != j["good"]]
    print(
        f"garden {seed}: finished {w.ready}, new bulbs in {len(good)} of 4 lamps after {w.now - w.first:.0f} s,",
        end=" ",
    )
    print(f"said something wrong about {wrong}, {w.truth['missed_box']} bulbs beside the box")
    for j in jobs:
        print(f"  lamp {j['lamp']}: {j['says']} in {j['seconds']} s, squeeze {j['squeeze']} N, bumps {j['bumps']}")
        if j["says"] != "done":
            print("    " + "; ".join(j["notes"]))
    print(f"  while driving: touched {touched} things, came as close as {100 * float(closest):.0f} cm")
    print(f"  computed in {time.time() - start:.0f} s")
    Path(file).write_text(json.dumps(dict(seed=int(seed), parked=w.parked, truth=w.truth, said=w.said)))
    cv2.imwrite(str(Path(file).with_suffix(".png")), w.picture())
