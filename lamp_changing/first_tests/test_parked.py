"""Can the arms change the bulb from the places where the robot parked?   test_parked.py FILE.json...  (of test_park.py)

The arms work in the scene of step 1, with the lamp, its pole and the wind as they were in the garden."""

import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
from test_screw import job

WIND, GUST = np.array([3.5, 2.0]), 1.5  # as in the garden


def one(a):
    k, kind, garden, (lamp, ahead, left, pole, height, yaw) = a
    c, s = np.cos(yaw), np.sin(yaw)
    wind = np.array([[c, s], [-s, c]]) @ WIND
    r = job((kind, 5000 + k), pole=pole, height=height, at=(ahead, left), blow=(*wind, GUST))
    hard = max([f for _, f in r["bumps"].values()], default=0)
    return kind, r["good"] and r["says"] == "done", f"garden {garden} lamp {lamp} {kind}: {r['says']}, touch {hard} N"


if __name__ == "__main__":
    jobs = []
    for file in sys.argv[1:]:
        g = json.loads(Path(file).read_text())
        jobs += [
            (len(jobs) + i, k, g["seed"], p)
            for i, (p, k) in enumerate((p, k) for p in g["parked"] for k in ("in", "out"))
        ]
    with Pool(12) as p:
        R = []
        for r in p.imap_unordered(one, jobs):
            R.append(r)
            print("  " + r[2], flush=True)
    for kind in ("in", "out"):
        print(f"screw {kind}: {sum(g for k, g, _ in R if k == kind)} of {sum(k == kind for k, *_ in R)}")
