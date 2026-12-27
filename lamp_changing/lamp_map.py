"""Keeps a list of the lamps on the map. A lamp counts once the lidar has seen it from two different places, and the beam
on which it hangs. The edge of a tree can look like a lamp, but it has no beam."""

from dataclasses import dataclass, field

import numpy as np

SAME = 0.7  # m, two finds closer than this are the same lamp
APART = 0.8  # m between two places that count as different
STANDS = 3  # so many points under a thing mean that it stands on something and does not hang


@dataclass
class Lamp:
    number: int = 0  # 0 until it is sure
    state: str = "maybe"  # maybe, found, done
    finds: list = field(default_factory=list)
    eyes: list = field(default_factory=list)  # from where it was seen
    beam: np.ndarray = field(default_factory=lambda: np.empty((0, 3)))  # points of what it hangs on
    missed: int = 0  # so often the robot looked from nearby and saw nothing there

    @property
    def place(self):
        return np.median(self.finds[-5:], axis=0)  # the newest ones fit the newest map

    @property
    def hook(self):
        """Where the lamp is attached. The wind pushes the lamp about 10 cm to the side, but the beam above it stays:
        its free end is next to the lamp, the other one at the pole. None if the lidar has not seen enough of it."""
        if len(self.beam) < 60:
            return None
        p = self.beam[:, :2]
        middle = np.median(p, 0)
        way = np.linalg.svd(p - p.mean(0), full_matrices=False)[2][0]
        way *= np.sign(way @ (self.place[:2] - middle)) or 1  # towards the free end
        along = (p - middle) @ way
        if np.ptp(np.quantile(along, [0.02, 0.98])) < 0.5:
            return None
        return middle + (np.quantile(along, 0.98) - 0.05) * way  # the beam goes on 5 cm behind the hook


def beam_above(points, p, most=400):
    """the points of the beam above a lamp"""
    up = points[:, 2] - p[2]
    found = points[(up > 0.85) & (up < 1.45) & (np.hypot(*(points[:, :2] - p[:2]).T) < 1.05)]
    return found[:: max(1, len(found) // most)]


def hangs(points, p):
    """A lamp has nothing under it, but a bird house has a pole"""
    side = np.hypot(*(points[:, :2] - p[:2]).T)
    under = (side < 0.15) & (points[:, 2] < p[2] - 0.35) & (points[:, 2] > max(0.2, p[2] - 1.1))
    return under.sum() < STANDS


class LampMap:
    def __init__(self):
        self.lamps = []

    @property
    def sure(self):
        return [x for x in self.lamps if x.number]

    def picture(self, places, beams, eye, near=5.0):
        """enters all finds of one picture and forgets unsure ones that it should show but does not"""
        for p in places:
            self.add(p, eye)
        for p, beam in zip(places, beams):
            x = min(self.lamps, key=lambda x: np.hypot(*(x.place - p)[:2]))
            x.beam = np.concatenate([x.beam, beam])[-6000:]
        new = []
        for x in self.lamps:
            if not x.number and len(x.eyes) >= 2 and len(x.finds) >= 3 and x.hook is not None:
                x.number, x.state = len(self.sure) + 1, "found"
                new.append(x)
        for x in self.lamps:
            if not x.number and np.hypot(*(x.place - eye)[:2]) < near:
                x.missed += all(np.hypot(*(x.place - p)[:2]) > SAME for p in places)
        self.lamps = [x for x in self.lamps if x.number or x.missed < 2 + 2 * len(x.finds)]
        return new

    def add(self, p, eye):
        """`p` is a find on the map, `eye` the place of the lidar"""
        near = [x for x in self.lamps if np.hypot(*(x.place - p)[:2]) < SAME]
        lamp = min(near, key=lambda x: np.hypot(*(x.place - p)[:2])) if near else Lamp()
        if not near:
            self.lamps.append(lamp)
        lamp.finds.append(np.asarray(p, float))
        if all(np.hypot(*(eye - e)[:2]) > APART for e in lamp.eyes):
            lamp.eyes.append(np.asarray(eye, float))
