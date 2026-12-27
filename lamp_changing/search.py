"""Where should the robot look next? It wants to see every place in the garden from nearby, as only then it finds lamps."""

import numpy as np
from scipy import ndimage

CELL = 0.1  # m
HALF = 30.0  # m, the plan reaches this far around the origin of the map
SEE = 5.0  # m, from here the lidar finds a lamp for sure
ROOM = 0.70  # m from the middle of the robot to the next thing
ENOUGH = 1.5  # m^2 of new ground, less is not worth the way
FAR = 0.12  # per m: how much a long way counts against a place
UNKNOWN, FREE, FULL = -1, 0, 1
N = round(2 * HALF / CELL)


def cell(p):
    k = np.floor((np.asarray(p) + HALF) / CELL).astype(int)
    return k[..., 0], k[..., 1]


def place(i, j):
    return np.stack([i, j], -1) * CELL - HALF + CELL / 2


class Search:
    def __init__(self, random):
        self.random = random
        self.map = np.full((N, N), UNKNOWN, np.int8)
        self.high = np.zeros((N, N), bool)  # things that are not on the map of the SLAM, such as lamps and tree crowns
        self.seen = np.zeros((N, N), bool)  # from less than SEE
        self.bad = []  # places that the robot could not reach
        a, self.reach = np.arange(240) * 2 * np.pi / 240, np.arange(1, round(SEE / CELL) + 1) * CELL
        self.rays = np.stack([np.cos(a), np.sin(a)], -1)[:, None] * self.reach[:, None]

    @staticmethod
    def _cells(shape, resolution, origin):
        rows, columns = np.indices(shape)
        return cell(np.stack([columns, rows], -1) * resolution + origin + resolution / 2)

    def update_high(self, costs, resolution, origin):
        """`costs` is the map of Nav2: 100 where something is in the way at any height"""
        i, j = self._cells(costs.shape, resolution, origin)
        self.high[:] = False
        self.high[i[costs == 100], j[costs == 100]] = True

    def update(self, cells, resolution, origin):
        """`cells` is the map of the SLAM: -1 unknown, 0 free, 100 occupied"""
        i, j = self._cells(cells.shape, resolution, origin)
        self.map[:] = UNKNOWN
        free = (cells >= 0) & (cells < 50)
        self.map[i[free], j[free]] = FREE
        full = cells >= 50
        self.map[i[full], j[full]] = FULL

    def view(self, p):
        """The cells that the lidar sees from a place, up to the first thing in the way"""
        i, j = cell(np.asarray(p)[:2] + self.rays)
        kind = self.map[i, j]
        open_ = np.cumsum(kind == FULL, 1) == 0
        open_ &= np.cumsum(kind == UNKNOWN, 1) < 15  # it cannot promise what is far behind the edge of the map
        return i[open_], j[open_]

    def look(self, p):
        self.seen[self.view(p)] = True

    def gain(self, p):
        """New ground in m^2"""
        i, j = self.view(p)
        new = np.unique(i[~self.seen[i, j]] * N + j[~self.seen[i, j]])
        return len(new) * CELL**2

    def ways(self, start):
        """How far is the way to every place that the robot can reach? -1 where it cannot"""
        room = ndimage.distance_transform_edt((self.map != FULL) & ~self.high) * CELL
        ok = (self.map == FREE) & (room > ROOM)
        i, j = cell(start)
        ok[i - 7 : i + 8, j - 7 : j + 8] |= self.map[i - 7 : i + 8, j - 7 : j + 8] == FREE  # it already stands there
        far, front, k = np.full((N, N), -1.0), np.zeros((N, N), bool), 0
        front[i, j] = True
        far[i, j] = 0
        plus, square = ndimage.generate_binary_structure(2, 1), np.ones((3, 3), bool)
        while front.any():
            k += 1
            front = ndimage.binary_dilation(front, plus if k % 2 else square) & ok & (far < 0)
            far[front] = k * CELL * 1.2
        return far

    def next(self, start, tries=200):
        """The place with the most new ground for the way, or None if there is nothing left to see"""
        far = self.ways(start)
        i, j = np.nonzero(far > 0.5)
        if not len(i):
            return None
        chosen = self.random.permutation(len(i))[:tries]
        best = None
        for p in place(i[chosen], j[chosen]):
            if any(np.hypot(*(p - b)) < 0.6 for b in self.bad):
                continue
            new = self.gain(p)
            worth = new * np.exp(-FAR * far[cell(p)])
            if new > ENOUGH and (best is None or worth > best[0]):
                best = worth, new, p
        return best and best[1:]
