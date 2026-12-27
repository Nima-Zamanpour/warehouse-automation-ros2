"""Where should the robot stand to change a bulb? It tries all directions around the lamp on the map."""

from dataclasses import dataclass

import numpy as np

AHEAD = 0.6, 0.5, 0.7  # m from the middle of the robot to the lamp: there both arms can work, the best one first
BACK = 0.75  # m, from so far behind it drives in slowly
LONG, WIDE = 0.57, 0.51  # m, half the robot with its folded arms and 5 cm of space
TURNS = 36
BEHIND = np.radians(95)  # the pole may be behind the lamp or beside it, but not on the side of the robot (test_side.py)


@dataclass
class Place:
    pose: np.ndarray  # x, y, direction on the map
    start: np.ndarray  # from here it drives in
    pole: float | None  # direction of the pole as seen from the robot, 0 is behind the lamp
    cost: float
    ahead: float


class Ground:
    """What is in the way on the map: `low` things from the SLAM, `high` ones from the obstacle map of Nav2"""

    def __init__(self, cells, costs, resolution, origin, high_origin):
        self.size, self.origin, self.high_origin = resolution, origin, high_origin
        self.low, self.high = (cells < 0) | (cells >= 50), costs == 100
        rows, columns = np.nonzero(cells >= 50)
        self.things = np.stack([columns, rows], -1) * resolution + origin + resolution / 2

    def _at(self, grid, origin, p):
        j, i = np.floor((p - origin) / self.size).astype(int).T
        inside = (i >= 0) & (j >= 0) & (i < grid.shape[0]) & (j < grid.shape[1])
        out = np.ones(len(p), bool)
        out[inside] = grid[i[inside], j[inside]]
        return out

    def free(self, pose, lamp):
        """The robot fits there. The lamp itself may hang above its front."""
        x, y = np.meshgrid(np.arange(-LONG, LONG + 0.01, 0.05), np.arange(-WIDE, WIDE + 0.01, 0.05))
        c, s = np.cos(pose[2]), np.sin(pose[2])
        p = np.stack([x.ravel(), y.ravel()], 1) @ np.array([[c, s], [-s, c]]) + pose[:2]
        others = np.hypot(*(p - lamp).T) > 0.45
        return not (self._at(self.low, self.origin, p).any() or self._at(self.high, self.high_origin, p[others]).any())

    def pole(self, lamp):
        """direction from the lamp to its pole on the map, or None"""
        far = np.hypot(*(self.things - lamp).T)
        near = self.things[(far > 0.45) & (far < 1.05)]
        return np.arctan2(*(near.mean(0) - lamp)[::-1]) if len(near) else None


def places(ground, lamp, robot, bad=()):
    """All places from which both arms can work, best first. `bad` are places where it did not work
    before. It tries other directions first, then the same one from another distance."""
    out, pole = [], ground.pole(lamp)
    for a in np.arange(TURNS) * 2 * np.pi / TURNS:
        tried = [b.ahead for b in bad if abs(turn(a - b.pose[2])) < 0.3]
        way = np.array([np.cos(a), np.sin(a)])
        side = None if pole is None else turn(pole - a)
        if side is not None and abs(side) > BEHIND:
            continue
        for ahead in AHEAD:
            if ahead in tried:
                continue
            steps = [np.array([*(lamp - (ahead + b) * way), a]) for b in np.linspace(0, BACK, 6)]
            if all(ground.free(p, lamp) for p in steps):
                cost = np.hypot(*(steps[-1] - robot)[:2]) + 0.5 * abs(side or 0)  # rather with the pole behind
                cost += 100 * bool(tried) + 10 * abs(ahead - AHEAD[0])
                out.append(Place(steps[0], steps[-1], side, cost, ahead))
                break
    return sorted(out, key=lambda x: x.cost)


def turn(a):
    return (a + np.pi) % (2 * np.pi) - np.pi
