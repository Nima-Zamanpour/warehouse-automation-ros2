"""Both arms on the Husky: the left one catches the swinging lamp, the right one screws.   test_screw.py in|out FIRST LAST"""

import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from scene import HANG  # noqa: E402
from skills import Job  # noqa: E402
from world import World  # noqa: E402


def job(a, on_step=None, pole=0.0, height=HANG[2], at=None, blow=None):
    """`at` is where the hook is as seen from the robot, `blow` the wind. Both are random if nothing is given."""
    kind, seed = a
    t, r = time.time(), np.random.default_rng(seed + 10_000)
    here, wind = (r.uniform(0.5, 0.7), r.uniform(-0.1, 0.1)), (r.uniform(0, 5), r.uniform(0.5, 1.5))
    w = World(seed, at or here, wind, hang=(*HANG[:2], height), pole=pole)
    if blow:
        w.wind.mean, w.wind.gust = np.array([*blow[:2], 0]), blow[2]
    w.on_step = on_step and (lambda: on_step(w))
    w.bulb_in_hand() if kind == "in" else w.bulb_in_lamp()
    j = Job(w)
    says = w.run(j.work(kind == "in"))
    w.run(w.left.wait(2))
    good = 22.0 < w.depth < 23.2 if kind == "in" else w.in_hand
    return dict(
        seed=seed, says=says or "done", good=bool(good), depth=round(w.depth, 1), bumps=w.bumps, seconds=round(w.d.time),
        glass=round(w.hardest), force=[a.most.round(1).tolist() for a in w.arms.values()], notes=j.notes, took=round(time.time() - t),
    )  # fmt: skip


if __name__ == "__main__":
    kind, first, last = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    R = []
    with Pool(int(sys.argv[4]) if len(sys.argv) > 4 else 10) as p:
        for r in p.imap_unordered(
            job, [(kind, s) for s in (range(first, last) if len(sys.argv) < 6 else map(int, sys.argv[5].split(",")))]
        ):
            R.append(r)
            if not (r["good"] and r["says"] == "done" and not r["bumps"]) or last - first < 5:
                print(r, flush=True)
    done = [r for r in R if r["says"] == "done"]
    print(
        f"{kind}: {sum(r['good'] for r in done)} of {len(R)} good, said done but was not: {sum(not r['good'] for r in done)}"
    )
    print(
        f"touched something: {sum(bool(r['bumps']) for r in R)}, hardest squeeze of the glass: {max(r['glass'] for r in R)} N"
    )
    print("largest force and torque, left and right arm:", np.max([r["force"] for r in R], 0).tolist())
    print(f"mean time {np.mean([r['seconds'] for r in R]):.0f} s, computed in up to {max(r['took'] for r in R)} s")
