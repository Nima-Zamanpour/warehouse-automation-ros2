"""Decides which robot does which order, and which robot may drive into which zone. Knows nothing about ROS."""

import math
from dataclasses import dataclass, field

from .roads import Roads


class Traffic:
    """Who owns which zone. Works like a traffic light at the end of each zone."""

    def __init__(self, zones) -> None:
        self.owners = dict.fromkeys(zones)
        self.waiting = {zone: [] for zone in self.owners}  # robots, the first one came first

    def reserve(self, robot: str, zone: str) -> bool:
        """Whether the robot may drive in. If not, it keeps its place in the queue."""
        owner, queue = self.owners[zone], self.waiting[zone]
        if owner == robot:
            return True
        if robot not in queue:
            queue.append(robot)
        if owner is None and queue[0] == robot:
            queue.pop(0)
            self.owners[zone] = robot
            return True
        return False

    def release(self, robot: str, zone: str) -> None:
        if self.owners[zone] == robot:
            self.owners[zone] = None
        if robot in self.waiting[zone]:
            self.waiting[zone].remove(robot)


@dataclass
class Order:
    source: str
    goal: str
    number: int
    robot: str | None = None
    data: object = None  # whatever the caller needs to answer
    shelf: str | None = None  # name of the shelf, while a robot carries it
    at_shelf: bool = False  # from here on, the robot may have moved or lifted the shelf
    handed_over: bool = False  # it already comes from a robot that failed


@dataclass
class Robot:
    name: str
    road: str  # the last point of the road, or the one next to its home
    at_home: bool = True
    order: Order | None = None
    connected: bool = False
    out_of_order: bool = False  # it gets no orders until a person has put it back into service


@dataclass
class Scheduler:
    """Gives the orders to the robots: the oldest one that can start now goes to the free robot that is closest."""

    roads: Roads
    shelves: dict  # place -> name of the shelf that stands there
    robots: dict = field(init=False)
    orders: list = field(default_factory=list)  # not finished yet
    count: int = 0

    def __post_init__(self) -> None:
        self.robots = {name: Robot(name, home.road) for name, home in self.roads.homes.items()}

    def add(self, source: str, goal: str, data=None) -> Order:
        """Raises a ValueError if the order makes no sense."""
        for place in (source, goal):
            if place not in self.roads.places:
                raise ValueError(f"There is no place '{place}'")
        if source == goal:
            raise ValueError("The shelf is already there")
        self.count += 1
        order = Order(source, goal, self.count, data=data)
        self.orders.append(order)
        return order

    def can_start(self, order: Order) -> bool:
        """There has to be a shelf at its source. The goal has to be free, and no other robot may be on the way there."""
        others = [other for other in self.orders if other.robot is not None]
        return (
            order.source in self.shelves
            and all(order.source != other.source for other in others)
            and order.goal not in self.shelves
            and all(order.goal != other.goal for other in others)
        )

    def assign(self) -> list[Order]:
        """The orders that start now."""
        started = []
        for order in self.orders:
            if order.robot is not None or not self.can_start(order):
                continue
            free = [r for r in self.robots.values() if r.connected and not r.out_of_order and r.order is None]
            if not free:
                break
            target = self.roads.places[order.source].road
            best = min(free, key=lambda robot: self._distance(robot, target))
            best.order, order.robot = order, best.name
            started.append(order)
        return started

    def picked_up(self, order: Order) -> None:
        """The robot has lifted the shelf, so the source is free for the next one."""
        order.shelf = self.shelves.pop(order.source, None)

    def put_back(self, order: Order) -> None:
        """The robot did not accept the order. It keeps its place in the queue and waits for the next free robot."""
        self.robots[order.robot].order = None
        order.robot = None

    def fail(self, order: Order) -> bool:
        """The robot has failed. Returns whether another one can do the order.

        Only on the way to the shelf: later, the shelf may stand somewhere else, or still be on the robot. And only
        once: if two robots fail with the same order, a third one would probably fail too.
        """
        if order.at_shelf or order.handed_over:
            self.finish(order, False)
            return False
        order.handed_over = True
        self.put_back(order)
        return True

    def finish(self, order: Order, success: bool) -> None:
        self.orders.remove(order)
        if order.robot is not None:
            self.robots[order.robot].order = None
        if success:
            shelf = self.shelves.pop(order.source, None)
            self.shelves[order.goal] = order.shelf or shelf or order.source

    def _distance(self, robot: Robot, target: str) -> float:
        extra = 0.0
        if robot.at_home:
            home = self.roads.homes[robot.name].pose
            point = self.roads.points[self.roads.names.index(robot.road)]
            extra = math.hypot(home[0] - point.x, home[1] - point.y)
        return extra + self.roads.distance(robot.road, target)
