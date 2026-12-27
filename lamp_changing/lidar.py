"""The Ouster OS1 and the search for the lamp in its point cloud."""

import mujoco
import numpy as np
from scipy.spatial import cKDTree

LINES, STEPS, VIEW, NOISE, RANGE = 32, 1024, np.radians(22.5), 0.015, 20.0


def scan(m, d, random):
    """One turn of the lidar, ten per second. The mast shakes a little, so every turn hits other places.

    Returns the points of the surroundings and those on the robot itself."""
    at = d.site("lidar").xpos.copy()
    frame = d.site("lidar").xmat.reshape(3, 3)
    up = np.linspace(-VIEW, VIEW, LINES) + random.normal(0, 0.012)
    round_ = (np.arange(STEPS) + random.uniform()) * 2 * np.pi / STEPS
    e, a = np.meshgrid(up, round_, indexing="ij")
    rays = np.stack([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)], -1).reshape(-1, 3) @ frame.T
    far, hit = np.zeros(len(rays)), np.zeros(len(rays), np.int32)
    groups = np.array([1, 1, 1, 0, 0, 0], np.uint8)
    lidar = m.body("lidar").id
    mujoco.mj_multiRay(m, d, at, rays.ravel(), groups, 1, lidar, hit, far, None, len(rays), RANGE)
    robot = m.body("robot").id
    own = m.body_rootid[m.geom_bodyid[hit]] == robot  # the robot knows its own shape
    points = at + rays * (far + random.normal(0, NOISE, len(far)))[:, None]
    return points[(far > 0) & ~own], points[(far > 0) & own]


def find_lamp(p, own, eye, turns, size=0.20, low=1.1, high=2.3):
    """Looks for a small thing in the air: many points close together and few around them.

    If something nearer hides the space beside it (`own` is the robot itself), it could be a part of something large,
    so that counts against it. `turns` is the number of scans in the cloud.
    Returns places as (score, x, y, z), best first. Below a score of 0.5 the robot should look from another place."""
    everything = np.concatenate([p, own]) - eye
    c = p[(p[:, 2] > low) & (p[:, 2] < high)]
    p = p[(p[:, 2] > low - 0.8) & (p[:, 2] < high + 0.8)]
    if not len(c):
        return []
    tree, places = cKDTree(p), []
    for k in np.unique(np.round(c / 0.08).astype(int), axis=0) * 0.08:
        near = tree.query_ball_point(k, size)
        if len(near) < 15:
            continue
        k = p[near].mean(0)
        near = tree.query_ball_point(k, size)
        inner, outer = (tree.query_ball_point(k, size + x, return_length=True) for x in (0.07, 0.32))
        count, around, far = len(near), outer - inner, np.linalg.norm(k - eye)
        score = min(1, count * far**2 / 900) * count / (count + 2 * around + 5)
        if score > 0.5 and np.ptp(p[near][:, :2], axis=0).max() > 0.16:
            places.append((score * (1 - _hidden(everything, k - eye, size, turns)), *k))
    return sorted(places, reverse=True)


def _hidden(points, to, size, turns):
    """How much of the ring around a place is hidden behind something nearer, from 0 to 1?"""
    far, inner, outer = np.linalg.norm(to), size + 0.07, size + 0.32
    length = np.linalg.norm(points, axis=1)
    angle = np.linalg.norm(points / length[:, None] - to / far, axis=1)
    hidden = ((angle > inner / far) & (angle < outer / far) & (length < far - 0.4)).sum()
    rays = turns * LINES * STEPS / (4 * np.pi * np.sin(VIEW))  # per unit of solid angle
    return min(1.0, hidden / (rays * np.pi * (outer**2 - inner**2) / far**2))


def flat_scan(points, low, high, count=720):
    """The nearest point in each direction between two heights, as a flat lidar would see it. `points` are from the
    lidar. Directions start at -180 degrees, and inf means that there is nothing."""
    p = points[(points[:, 2] > low) & (points[:, 2] < high)]
    ranges = np.full(count, np.inf)
    angle = np.arctan2(p[:, 1], p[:, 0]) + np.pi
    np.minimum.at(ranges, np.round(angle * count / (2 * np.pi)).astype(int) % count, np.hypot(p[:, 0], p[:, 1]))
    return ranges
