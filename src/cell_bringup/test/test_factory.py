"""Everything together: two lines empty their shelves, the network sorts the bins, and the storing arm fills a shelf.

The default is one bin per line. With SLOTS=all, each line takes all six bins, and two shelves get full.
With TWO_ARMS=true, line 1 has a second sorting arm and ten cubes in each bin.
"""

import math
import os
import subprocess
import sys
import threading
import unittest
from pathlib import Path

import launch_testing.actions
import launch_testing.markers
import pytest
import rclpy
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch_ros.substitutions import FindPackageShare

sys.path.insert(0, str(Path(__file__).parent))
from sorting import Truth, misplaced  # noqa: E402

ALL = "top_left;top_right;middle_left;middle_right;bottom_left;bottom_right"
TWO_ARMS = os.environ.get("TWO_ARMS", "false")
SLOTS = os.environ.get("SLOTS", "top_left").replace("all", ALL)
STORE = ["top_left", "middle_left", "bottom_left", "top_right", "middle_right", "bottom_right"]
COLORS = ("blue", "green", "yellow")
FEET = {"line1": (2.5, 4.0), "line2": (6.3, 4.0)}  # of the bin arms
PLACES = {"full1": (-7.2, 2.0), "full2": (-7.2, 0.0), "storing": (-5.015, 9.14)}  # of the shelves at the end
BINS = 2 * len(SLOTS.split(";"))
# The empty shelf of line 1 has to wait until "storing" is free. With more bins, the one of line 2 also goes there.
WORK = {
    "line_slots": SLOTS,
    "store_slots": ";".join(STORE[:BINS]),
    "full": "full1" if BINS <= 6 else "full1;full2",
    "line2_next": "full2" if BINS <= 6 else "storing",
}
TIMEOUT = 900 + 150 * BINS


@pytest.mark.launch_test
@launch_testing.markers.keep_alive
def generate_test_description():
    return LaunchDescription(
        [
            IncludeLaunchDescription(
                [FindPackageShare("cell_bringup"), "/launch/factory.launch.py"],
                launch_arguments={
                    "headless": "true", "speed": "2", "seed": os.environ.get("SEED", "1"), "two_arms": TWO_ARMS,
                }.items(),
            ),
            launch_testing.actions.ReadyToTest(),
        ]
    )


class TestFactory(unittest.TestCase):
    def test_bins_are_sorted_and_stored(self):
        rclpy.init()
        truth = Truth()
        before = truth.positions("network")
        work = ["ros2", "launch", "cell_bringup", "work.launch.py", *(f"{name}:={value}" for name, value in WORK.items())]
        process = subprocess.Popen(work, stdout=subprocess.PIPE, text=True)
        timer = threading.Timer(TIMEOUT, process.terminate)
        timer.start()
        log = ""
        for line in process.stdout:
            print(line, end="", flush=True)
            log += line
        timer.cancel()
        self.assertEqual(log.count("The tree ended with SUCCESS"), 3)

        after = truth.positions("network")
        shelves = {}  # by the place where they stand now
        for name, p in after.items():
            if name.startswith("shelf"):
                place = min(PLACES, key=lambda key: math.dist(PLACES[key], p[:2]))
                print(f"{name} is at {place}: x {p[0]:.3f}, y {p[1]:.3f}")
                self.assertLess(math.dist(PLACES[place], p[:2]), 0.08, name)
                shelves[place] = name
        self.assertEqual(len(shelves), 3)
        self.assertEqual(shelves["full1"], "shelf_storing")

        stored = []
        for place in ("full1", "full2") if BINS > 6 else ("full1",):
            x, y, _ = after[shelves[place]]
            inside = [n for n, p in after.items() if n.startswith("bin") and max(abs(p[0] - x), abs(p[1] - y)) < 0.5]
            self.assertEqual(len(inside), min(BINS, 6), place)
            stored += inside

        # Every bin has cubes of one colour
        cubes = {n: p for n, p in after.items() if n.split("_")[0] in COLORS and _moved(before[n], p)}
        in_bins = 0
        for name in stored:
            x, y, z = after[name]
            inside = [n for n, c in cubes.items() if abs(c[0] - x) < 0.3 and abs(c[1] - y) < 0.2 and abs(c[2] - z) < 0.15]
            print(name, inside)
            self.assertEqual(len({n.split("_")[0] for n in inside}), 1, name)
            in_bins += len(inside)
            for cube in inside:
                del cubes[cube]
        sorted_out = 0
        for line, (x, y) in FEET.items():
            two_arms = line == "line1" and TWO_ARMS == "true"
            # Some cubes only came along: their bin is still in the shelf
            near = {n: (c[0] - x, c[1] - y, c[2]) for n, c in cubes.items() if abs(c[0] - x) < 1.3 and c[1] > 5.5}
            local = {n: c for n, c in near.items() if c[0] < -0.3 or (two_arms and c[0] > 0.3)}
            self.assertEqual(misplaced(local, two_arms), {})
            sorted_out += len(local)
        print(f"{in_bins} cubes stayed in their bins, {sorted_out} cubes were sorted out")
        rclpy.shutdown()


def _moved(before, after) -> bool:
    return max(abs(a - b) for a, b in zip(before, after)) > 0.1
