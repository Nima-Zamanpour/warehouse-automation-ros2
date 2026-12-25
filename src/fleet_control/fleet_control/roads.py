"""The road and the shelf places from warehouse.yaml."""

import math
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True)
class Point:
    name: str
    x: float
    y: float
    zone: str


@dataclass(frozen=True)
class Place:
    name: str
    pose: tuple  # x, y, yaw in radians
    road: str
    heading: float = 0.0  # radians
    distance: float = 1.2
    side: tuple | None = None

    @property
    def look_out(self) -> tuple:
        """Pose of an empty robot in front of the shelf."""
        x, y, _ = self.pose
        return x - self.distance * math.cos(self.heading), y - self.distance * math.sin(self.heading), self.heading


class Roads:
    def __init__(self, settings: dict) -> None:
        self.points = [Point(name, x, y, zone) for name, (x, y, zone) in settings["road"].items()]
        self.names = [point.name for point in self.points]
        self.places = {name: _place(name, entry) for name, entry in settings["places"].items()}
        self.homes = {name: _place(name, entry) for name, entry in settings["homes"].items()}
        for place in [*self.places.values(), *self.homes.values()]:
            if place.road not in self.names:
                raise ValueError(f"{place.name}: the road has no point '{place.road}'")
        self.zones = list(dict.fromkeys(point.zone for point in self.points))
        borders = sum(a.zone != b.zone for a, b in zip(self.points, self.points[1:] + self.points[:1]))
        if borders != len(self.zones):
            raise ValueError("Each zone must be one piece of the road")
        if len(self.homes) >= len(self.zones):
            raise ValueError("There must be more zones than robots, or they could block each other for ever")

    @classmethod
    def load(cls, path) -> "Roads":
        return cls(yaml.safe_load(Path(path).read_text()))

    def route(self, start: str | None, goal: str) -> list[Point]:
        """The points to pass, in driving direction, up to ``goal``. ``start`` is the last point, or None at home.

        It is empty if the robot is already there.
        """
        end = self.names.index(goal)
        if start is None:
            return [self.points[end]]
        first = self.names.index(start)
        count = (end - first) % len(self.points)
        return [self.points[(first + i) % len(self.points)] for i in range(1, count + 1)]

    def zone(self, point: str) -> str:
        return self.points[self.names.index(point)].zone

    def distance(self, start: str, goal: str) -> float:
        """Along the road, in metres."""
        points = [self.points[self.names.index(start)], *self.route(start, goal)]
        return sum(math.hypot(b.x - a.x, b.y - a.y) for a, b in zip(points, points[1:]))


def _place(name: str, entry: dict) -> Place:
    options = {}
    if "heading" in entry:
        options["heading"] = math.radians(entry["heading"])
    if "distance" in entry:
        options["distance"] = float(entry["distance"])
    if "side" in entry:
        options["side"] = tuple(map(float, entry["side"]))
    pose = float(entry["x"]), float(entry["y"]), math.radians(entry["yaw"])
    return Place(name, pose, entry["road"], **options)
