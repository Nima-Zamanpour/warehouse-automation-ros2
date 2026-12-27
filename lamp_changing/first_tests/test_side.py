"""From which side of the pole, and how high, can the arms change a bulb?   test_side.py FIRST LAST [PROCESSES]

Every seed is a job with one direction of the pole (0 is behind the lamp, as seen from the robot) and one height."""

import sys
from multiprocessing import Pool

import numpy as np
from test_screw import job

SIDES = range(-135, 181, 45)
HEIGHTS = (2.25, 2.375, 2.5)
CASES = [(kind, side, z) for z in HEIGHTS for side in SIDES for kind in ("in", "out")]


def one(seed):
    kind, side, z = CASES[seed % len(CASES)]
    return kind, side, z, job((kind, seed), pole=np.radians(side), height=z)


if __name__ == "__main__":
    good = {}
    with Pool(int(sys.argv[3]) if len(sys.argv) > 3 else 12) as p:
        for kind, side, z, r in p.imap_unordered(one, range(int(sys.argv[1]), int(sys.argv[2]))):
            ok = r["good"] and r["says"] == "done"
            hard = max([f for _, f in r["bumps"].values()], default=0)
            good.setdefault((side, z), []).append((ok, hard))
            if not ok or hard > 50:
                print(kind, side, z, r["says"], f"touch {hard} N", r["notes"][-1:], flush=True)
    print("pole   " + "".join(f"{z:>9} m" for z in HEIGHTS))
    for side in SIDES:
        cells = [good.get((side, z), []) for z in HEIGHTS]
        print(f"{side:>5}  " + "".join(f"{sum(o for o, _ in c):>8}/{len(c)} " for c in cells))
