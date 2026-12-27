"""Where must the robot park, so that both arms can work at the lamp without touching anything?

The left gripper holds the neck of the lamp. The right one comes from below with a bulb, goes in and turns its last joint."""

import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from bulb import DEPTH, GLASS_AT  # noqa: E402
from scene import HANG, NECK, SOCKET, build  # noqa: E402

IN = np.array([0, 0, -SOCKET + DEPTH + GLASS_AT])  # middle of the glass when the bulb is tight
LOWER = np.linspace(0, -0.16, 9)  # the way down when the bulb is out


class Arms:
    def __init__(self, m, names):
        self.m, self.d = m, mujoco.MjData(m)
        self.q = {s: np.array([m.joint(s + n).qposadr[0] for n in names]) for s in ("left_", "right_")}
        self.v = {s: np.array([m.joint(s + n).dofadr[0] for n in names]) for s in ("left_", "right_")}
        for s in self.q:  # half open grippers
            for k in ("right_driver_joint", "left_driver_joint", "right_spring_link_joint", "left_spring_link_joint"):
                self.d.joint(s + "gripper_" + k).qpos[0] = 0.22
            for k in ("right_follower_joint", "left_follower_joint"):
                self.d.joint(s + "gripper_" + k).qpos[0] = -0.22
        geoms, body = range(m.ngeom), lambda g: m.body(m.geom_bodyid[g]).name
        self.arm = {s: [g for g in geoms if body(g).startswith(s) and m.geom_group[g] != 3] for s in self.q}
        self.links = {
            s: [g for g in self.arm[s] if "wrist" in body(g) or "gripper" in body(g) or "head" in body(g)]
            for s in self.q
        }
        self.upper = {
            s: [g for g in self.arm[s] if "forearm" in body(g) or "upper" in body(g) or "shoulder" in body(g)]
            for s in self.q
        }
        self.platform = [g for g in geoms if body(g) in ("husky", "mount", "lidar")]
        self.lamp = [g for g in geoms if m.geom(g).name.startswith(("shade_", "cable", "pole"))]
        self.neck = [m.geom("neck").id]

    def solve(self, side, pos, rot, start):
        m, d, q, v = self.m, self.d, self.q[side], self.v[side]
        site, jac, u, w = m.site(side + "grip").id, np.zeros((6, m.nv)), np.empty(4), np.empty(3)
        x = np.array(start, float)
        for _ in range(150):
            d.qpos[q] = x
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mju_mat2Quat(u, (rot @ d.site_xmat[site].reshape(3, 3).T).ravel())
            mujoco.mju_quat2Vel(w, u, 1.0)
            e = np.r_[pos - d.site_xpos[site], w]
            if abs(e).max() < 5e-4:
                return x
            mujoco.mj_jacSite(m, d, jac[:3], jac[3:], site)
            j = jac[:, v]
            step = j.T @ np.linalg.solve(j @ j.T + 1e-3 * np.eye(6), e)
            x += step * min(1, 0.25 / abs(step).max())
        return None

    def gap(self, a, b, far=0.05):
        """smallest distance between two groups"""
        m, d, best = self.m, self.d, far
        for i in a:
            for j in b:
                if np.linalg.norm(d.geom_xpos[i] - d.geom_xpos[j]) < m.geom_rbound[i] + m.geom_rbound[j] + best:
                    best = min(best, mujoco.mj_geomDistance(m, d, i, j, best, None))
        return best

    def own_gap(self, side):
        base = [g for g in self.platform]
        return min(
            self.gap(self.upper[side] + self.links[side], base, 0.02),
            self.gap(self.links[side], self.upper[side][:-1], 0.02),
        )


def frame(z, x):
    return np.stack([x, np.cross(z, x), z], 1)


def job(a):
    back, side, height = a
    hang = np.array([HANG[0], HANG[1], height + NECK])
    m, names = build([hang[0] - back, hang[1] - side], 0.0, hang)
    arms, r = Arms(m, names), np.random.default_rng(0)
    mujoco.mj_forward(m, arms.d)
    # left arm: from the side, any direction
    left, tried = [], np.zeros(4, int)
    for angle in np.radians([-90, -70, -50, -30, -10, 10]):
        z = np.array([np.cos(angle), np.sin(angle), 0])
        for flip in (1, -1):
            for _ in range(6):
                q = arms.solve(
                    "left_", hang - [0, 0, NECK], frame(z, np.array([-z[1], z[0], 0]) * flip), r.uniform(-2, 2, 6)
                )
                if q is None or abs(q).max() > 6.2:
                    continue
                free = arms.own_gap("left_") > 0.004, arms.gap(arms.arm["left_"], arms.lamp) > 0.004
                tried += [1, free[0], free[1], all(free)]
                if all(free):
                    left.append(q)
    best, found = 0, 0
    for _ in range(14):
        q = arms.solve("right_", hang + IN, frame(np.array([0, 0, 1.0]), np.array([1.0, 0, 0])), r.uniform(-2, 2, 6))
        if q is None or abs(q[:5]).max() > 6.2:
            continue
        way, x = [q], q
        for z in LOWER[1:]:
            x = arms.solve("right_", hang + IN + [0, 0, z], frame(np.array([0, 0, 1.0]), np.array([1.0, 0, 0])), x)
            if x is None or abs(x - way[-1]).max() > 0.5:
                break
            way.append(x)
        if len(way) < len(LOWER):
            continue
        poses = [np.r_[w[:5], w[5] + t] for w in way[::4] for t in np.arange(8) * np.pi / 4]
        free = 1.0
        for x in poses:  # the last joint may stand anywhere while it turns the bulb
            arms.d.qpos[arms.q["right_"]] = x
            mujoco.mj_kinematics(m, arms.d)
            free = min(free, arms.own_gap("right_"), arms.gap(arms.arm["right_"], arms.lamp + arms.neck))
            if free < 0.004:
                break
        if free < 0.004:
            continue
        found += 1
        for l in left[:12]:
            arms.d.qpos[arms.q["left_"]] = l
            clear = free
            for x in poses[::3]:
                arms.d.qpos[arms.q["right_"]] = x
                mujoco.mj_kinematics(m, arms.d)
                clear = min(clear, arms.gap(arms.arm["left_"], arms.arm["right_"], 0.05))
                if clear <= best:
                    break
            if clear > best:
                best, keep = clear, (l.round(3).tolist(), way[0].round(3).tolist())
    return a, tried.tolist(), found, 1000 * best, keep if best else None


if __name__ == "__main__":
    height = float(sys.argv[1])
    jobs = [(b, s, height) for b in (0.45, 0.6, 0.75, 0.9) for s in (-0.15, 0, 0.15)]
    with Pool(14) as p:
        for a, left, right, gap, keep in p.map(job, jobs, chunksize=1):
            print(
                f"neck {a[2]:.2f} m, robot {a[0]:.2f} m in front, {a[1]:+.2f} m to the side: left {left}, right {right}, free space {gap:.0f} mm"
            )
