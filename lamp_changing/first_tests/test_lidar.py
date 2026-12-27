"""Does the robot find the lamp from a random place? The lamp hangs at a random place too.   test_lidar.py FIRST LAST"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from husky import STOWED  # noqa: E402
from lidar import find_lamp, scan  # noqa: E402
from scene import Wind, build  # noqa: E402

THINGS = ((4.6, 1.2), (-1.4, 0.6), (0.9, 1.6))


def job(seed):
    r = np.random.default_rng(seed)
    hang = np.array([r.uniform(0.8, 4.2), r.uniform(2.7, 4.3), r.uniform(2.2, 2.6)])
    while True:
        at = r.uniform([-2, -3], [5, 2.2])
        if all(np.linalg.norm(at - x) > 1.3 for x in THINGS):
            break
    m, names = build(at, r.uniform(-3, 3), hang)
    d = mujoco.MjData(m)
    for side, q in STOWED.items():
        for n, x in zip(names, q):
            d.joint(side + n).qpos[0] = x
    mujoco.mj_forward(m, d)
    wind, cloud, truth = Wind(m, seed=seed), [], []
    wind.blow(d, 2)
    wind.blow(d, 2, lambda: (cloud.append(scan(m, d, r)), truth.append(d.body("socket").xpos.copy())))
    p, own = (np.concatenate(c) for c in zip(*cloud))
    truth = np.mean(truth, 0)
    t = time.time()
    best = find_lamp(p, own, d.site("lidar").xpos, len(cloud))
    t = time.time() - t
    miss = np.linalg.norm(np.array(best[0][1:3]) - truth[:2]) if best else 99
    return seed, int((np.linalg.norm(p - truth, axis=1) < 0.25).sum()), 1000 * miss, best[0][0] if best else 0, t


if __name__ == "__main__":
    with Pool(12) as p:
        R = p.map(job, range(int(sys.argv[1]), int(sys.argv[2])), chunksize=1)
    good = [r for r in R if r[2] < 250]
    print(f"lamp found {len(good)} of {len(R)}, {np.mean([r[2] for r in good]):.0f} mm off on average")
    print(f"lowest score when right {min(r[3] for r in good):.2f}, slowest search {max(r[4] for r in R):.1f} s")
    for r in R:
        if r not in good:
            print("missed: seed %d, %d points on the lamp, %.0f mm off, score %.2f" % r[:4])
