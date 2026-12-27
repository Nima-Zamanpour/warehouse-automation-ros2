"""The whole change in the garden, from a place where the robot could have parked.   test_change.py FIRST LAST [PROCESSES]"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from change import Change  # noqa: E402
from garden import build_garden, fold_arms  # noqa: E402
from night import Bulbs, Night  # noqa: E402
from scene import Wind  # noqa: E402


def one(seed, on_step=None):
    t, r = time.time(), np.random.default_rng(seed)
    g = build_garden(seed)
    m, d, k = g.model, mujoco.MjData(g.model), int(r.integers(4))
    fold_arms(m, d, g.joints)
    a = g.poles[k] - r.uniform(-np.pi / 2, np.pi / 2)  # the pole is behind the lamp or beside it
    ahead, left = 0.62 + r.normal(0, 0.035), r.normal(0, 0.04)  # as measured in test_park.py
    c, s = np.cos(a), np.sin(a)
    x, y = g.hooks[k][:2] - [c * ahead - s * left, s * ahead + c * left]
    b = m.body("robot").id
    m.body_pos[b, :2], m.body_quat[b] = [x, y], [np.cos(a / 2), 0, 0, np.sin(a / 2)]
    mujoco.mj_forward(m, d)
    bulbs, wind, slots = Bulbs(m, d, 4), Wind(m, seed=seed), [0, 1, 2, 3]
    for _ in range(300):  # the lamps begin to swing
        wind.gust_for(0.01)
        bulbs.rest()
        mujoco.mj_step(m, d, 10)
    w = Night(g, d, bulbs, k, (x, y, a), wind, seed)
    j = Change(w, slots)
    w.on_step = on_step
    says = w.run(j.change())
    good = w.finish()
    if on_step:  # the film shows the lamp for a moment
        w.run(w.left.wait(6))
    hard = {f"{a}-{b}": v for (a, b), v in w.bumps.items() if v[1] > 5}
    return seed, says or "done", good, round(d.time), round(time.time() - t), round(w.hardest), hard, j.notes


if __name__ == "__main__":
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 12) as p:
        R = []
        for r in p.imap_unordered(one, range(int(sys.argv[1]), int(sys.argv[2]))):
            R.append(r)
            print(*r[:6], r[6], *(r[7] if r[1] != "done" or len(sys.argv) > 4 else ()), sep=" | ", flush=True)
    done = [r for r in R if r[1] == "done"]
    print(f"{sum(r[2] for r in done)} of {len(R)} good, said done but was not: {sum(not r[2] for r in done)}")
    print(f"mean time {np.mean([r[3] for r in R]):.0f} s, computed in {np.mean([r[4] for r in R]):.0f} s")
    print(f"touched with more than 50 N: {sum(any(v[1] > 50 for v in r[6].values()) for r in R)}")
