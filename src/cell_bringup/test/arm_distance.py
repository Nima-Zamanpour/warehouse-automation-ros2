"""How close two sorting arms get to each other, from their joint angles. Every link is a capsule."""

import itertools

import numpy as np

# UR5e: turn, shift along z, shift along x, tilt of each joint (Denavit-Hartenberg)
UR5E = [
    (0.1625, 0, np.pi / 2), (0, -0.425, 0), (0, -0.3922, 0),
    (0.1333, 0, np.pi / 2), (0.0997, 0, -np.pi / 2), (0.0996, 0, 0),
]  # fmt: skip
NAMES = ("shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3")
JOINTS = [f"sorter_{name}_joint" for name in NAMES]
PEDESTAL, TUBE = 0.90, 0.26


def capsules(angles, foot, yaw: float) -> list:
    """(start, end, radius) of each link, with the foot at ``foot`` (x, y)."""
    turn = yaw + np.pi  # the first frame of the maker looks backwards
    pose = np.eye(4)
    pose[:2, :2] = [[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]]
    pose[:3, 3] = [*foot, PEDESTAL]
    frames = [pose]
    for angle, (d, a, tilt) in zip(angles, UR5E):
        c, s, ct, st = np.cos(angle), np.sin(angle), np.cos(tilt), np.sin(tilt)
        step = [[c, -s * ct, s * st, a * c], [s, c * ct, -c * st, a * s], [0, st, ct, d], [0, 0, 0, 1]]
        frames.append(frames[-1] @ np.array(step))
    at = [frame[:3, 3] for frame in frames]
    side = frames[1][:3, 2]  # the upper arm sits beside the shoulder
    tip = at[6] + TUBE * frames[6][:3, 2]
    return [
        (at[0], at[1], 0.07), (at[1], at[1] + 0.138 * side, 0.07), (at[1] + 0.138 * side, at[2] + 0.138 * side, 0.06),
        (at[2] + 0.138 * side, at[2], 0.06), (at[2], at[3], 0.055), (at[3], at[4], 0.05), (at[4], at[5], 0.05),
        (at[5], at[6], 0.05), (at[6], tip, 0.025),
    ]  # fmt: skip


def distance(first: list, second: list) -> float:
    return min(_segments(a, b, c, d) - r - s for (a, b, r), (c, d, s) in itertools.product(first, second))


def _segments(a, b, c, d) -> float:
    """The smallest distance between the lines a-b and c-d."""
    u, v, w = b - a, d - c, a - c
    uu, uv, vv, uw, vw = u @ u, u @ v, v @ v, u @ w, v @ w
    best = np.inf
    candidates = [(0.0, None), (1.0, None), (None, 0.0), (None, 1.0)]
    if uu * vv - uv * uv > 1e-12:
        s, t = (uv * vw - vv * uw) / (uu * vv - uv * uv), (uu * vw - uv * uw) / (uu * vv - uv * uv)
        if 0 <= s <= 1 and 0 <= t <= 1:
            candidates.append((s, t))
    for s, t in candidates:
        if t is None:
            t = np.clip((vw + s * uv) / vv, 0, 1) if vv > 0 else 0.0
        elif s is None:
            s = np.clip((t * uv - uw) / uu, 0, 1) if uu > 0 else 0.0
        best = min(best, float(np.linalg.norm(w + s * u - t * v)))
    return best
