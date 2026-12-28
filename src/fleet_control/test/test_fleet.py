"""Tests the road, the traffic rules and the scheduler without ROS."""

import random
from pathlib import Path

import numpy as np
import pytest
from fleet_control.roads import Roads
from fleet_control.robot_filter import hide
from fleet_control.scheduler import Scheduler, Traffic

WAREHOUSE = Path(__file__).resolve().parents[1] / "config" / "warehouse.yaml"


@pytest.fixture
def roads():
    return Roads.load(WAREHOUSE)


@pytest.fixture
def scheduler(roads):
    scheduler = Scheduler(roads, {"stock1": "a", "stock2": "b"})
    for robot in scheduler.robots.values():
        robot.connected = True
    return scheduler


def test_route_follows_the_ring(roads):
    assert [p.name for p in roads.route("yard", "line1")] == ["stock", "line2", "line1"]
    around = [p.name for p in roads.route("line1", "yard")]
    assert around[0] == "aisle_north" and around[-1] == "yard" and len(around) == len(roads.points) - 3
    assert roads.route("yard", "yard") == []
    assert [p.name for p in roads.route(None, "gate")] == ["gate"]


def test_waiting_points_are_far_from_other_zones(roads):
    # A robot with a shelf has a radius of 0.62 m. It waits at the last point of a zone.
    ring = [*roads.points, roads.points[0]]
    for point, following in zip(ring, ring[1:]):
        if point.zone == following.zone:
            continue
        for other in roads.points:
            if other.zone != point.zone:
                assert ((other.x - point.x) ** 2 + (other.y - point.y) ** 2) ** 0.5 > 1.7, (point.name, other.name)


def test_only_one_robot_in_a_zone():
    traffic = Traffic(["a", "b"])
    assert traffic.reserve("amr1", "a") and traffic.reserve("amr1", "a")
    assert not traffic.reserve("amr2", "a")
    assert traffic.reserve("amr2", "b")
    traffic.release("amr2", "a")  # it does not own it
    assert traffic.owners["a"] == "amr1"
    traffic.release("amr1", "a")
    assert traffic.reserve("amr2", "a")


def test_the_first_in_the_queue_is_the_first_to_go():
    traffic = Traffic(["a"])
    traffic.reserve("amr1", "a")
    assert not traffic.reserve("amr2", "a") and not traffic.reserve("amr3", "a")
    traffic.release("amr1", "a")
    assert not traffic.reserve("amr3", "a")
    assert traffic.reserve("amr2", "a")


@pytest.mark.parametrize("robots", [2, 5, 9])
def test_nobody_is_blocked_for_ever(roads, robots):
    """Robots drive around the ring in random order. Each one needs the next zone before it leaves its own."""
    assert robots < len(roads.zones)
    rng, traffic = random.Random(1), Traffic(roads.zones)
    names = [f"amr{i}" for i in range(robots)]
    where = {}
    for name, zone in zip(names, roads.zones):
        assert traffic.reserve(name, zone)
        where[name] = zone
    moves = dict.fromkeys(names, 0)
    for _ in range(5000):
        name = rng.choice(names)
        following = roads.zones[(roads.zones.index(where[name]) + 1) % len(roads.zones)]
        if traffic.reserve(name, following):
            traffic.release(name, where[name])
            where[name] = following
            moves[name] += 1
        assert len(set(where.values())) == robots
    assert min(moves.values()) > 50


def test_two_orders_at_the_same_time(scheduler):
    first, second = scheduler.add("stock1", "line1"), scheduler.add("stock2", "line2")
    assert scheduler.assign() == [first, second]
    assert first.robot == "amr1" and second.robot == "amr2"  # amr1 is closer to the road
    assert scheduler.assign() == []


def test_an_order_waits_until_its_goal_is_free(scheduler):
    first, second = scheduler.add("stock1", "line1"), scheduler.add("stock2", "line1")
    away = scheduler.add("line1", "storing")
    assert scheduler.assign() == [first]
    scheduler.picked_up(first)
    scheduler.finish(first, True)
    # Now line1 is occupied, so the shelf there has to go first, although its order came last
    assert scheduler.assign() == [away]
    assert not scheduler.can_start(second)
    scheduler.picked_up(away)
    assert scheduler.can_start(second)
    assert scheduler.assign() == [second]
    assert {first.robot, away.robot, second.robot} <= {"amr1", "amr2"}


def test_a_failed_order_frees_the_robot(scheduler):
    order = scheduler.add("stock1", "line1")
    scheduler.assign()
    scheduler.finish(order, False)
    assert scheduler.robots["amr1"].order is None
    assert scheduler.shelves == {"stock1": "a", "stock2": "b"}


def test_a_broken_robot_gets_no_orders(scheduler):
    scheduler.robots["amr1"].out_of_order = True
    order = scheduler.add("stock1", "line1")
    assert scheduler.assign() == [order] and order.robot == "amr2"
    scheduler.robots["amr1"].out_of_order = False
    second = scheduler.add("stock2", "line2")
    assert scheduler.assign() == [second] and second.robot == "amr1"


def test_another_robot_takes_over_an_order(scheduler):
    order, later = scheduler.add("stock1", "line1"), scheduler.add("stock2", "line1")
    assert scheduler.assign() == [order] and order.robot == "amr1"
    assert scheduler.fail(order)
    scheduler.robots["amr1"].out_of_order = True
    assert scheduler.assign() == [order] and order.robot == "amr2"  # it is still the first in the queue
    assert not scheduler.fail(order)  # two robots have tried
    assert scheduler.orders == [later]


def test_an_order_that_was_not_accepted_waits_again(scheduler):
    order = scheduler.add("stock1", "line1")
    for _ in range(3):
        assert scheduler.assign() == [order]
        scheduler.put_back(order)
        assert order.robot is None and scheduler.robots["amr1"].order is None
    assert not order.handed_over


def test_nobody_takes_over_after_the_robot_was_at_the_shelf(scheduler):
    # The robot can already have lifted the shelf, long before it says "picked up"
    order = scheduler.add("stock1", "line1")
    scheduler.assign()
    order.at_shelf = True
    assert not scheduler.fail(order)
    assert scheduler.orders == [] and scheduler.robots["amr1"].order is None


def test_a_shelf_keeps_its_name(scheduler):
    for source, goal in (("stock1", "line1"), ("line1", "storing"), ("storing", "full1")):
        order = scheduler.add(source, goal)
        assert scheduler.assign() == [order]
        scheduler.picked_up(order)
        assert "a" not in scheduler.shelves.values()  # it is on its way
        scheduler.finish(order, True)
        assert scheduler.shelves == {goal: "a", "stock2": "b"}


def test_orders_that_make_no_sense(scheduler):
    with pytest.raises(ValueError):
        scheduler.add("stock1", "nowhere")
    with pytest.raises(ValueError):
        scheduler.add("stock1", "stock1")


def test_other_robots_are_hidden_from_slam():
    angles = np.radians([0, 90, 180, 270])
    ranges = np.array([3.0, 3.0, 3.0, np.inf])
    lidar = np.array([1.0, 2.0, np.radians(90)])  # so the beams go to +y, -x, -y and +x
    result = hide(ranges, angles, lidar, [np.array([1.3, 5.2]), np.array([1.0, -8.0])])
    np.testing.assert_allclose(result, [0.0, 3.0, 3.0, np.inf])
    np.testing.assert_allclose(ranges[0], 3.0)  # the scan of Nav2 stays as it is
