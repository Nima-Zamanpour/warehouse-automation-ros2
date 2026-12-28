"""Tests the programs of the fleet and of a robot, with everything around them pretended. Needs ROS, no simulation."""

import importlib.util
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from fleet_control.roads import Roads
from fleet_control.scheduler import Scheduler, Traffic

pytest.importorskip("rclpy")
from action_msgs.msg import GoalStatus  # noqa: E402
from cell_interfaces.action import MoveShelf  # noqa: E402

PACKAGE = Path(__file__).resolve().parents[1]


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, PACKAGE / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


transporter_node, fleet_node = load("transporter_node"), load("fleet_node")


class Answer:
    """Of an action or a service. It is there at once, unless ``ready`` is False."""

    def __init__(self, value, ready: bool = True) -> None:
        self.value, self.ready = value, ready

    def done(self) -> bool:
        return self.ready

    def result(self):
        return self.value

    def set_result(self, value) -> None:
        self.value, self.ready = value, True
        self.then(self)

    def add_done_callback(self, callback) -> None:
        self.then = callback
        if self.ready:
            callback(self)

    def then(self, _) -> None:
        pass


class Robot(transporter_node.Transporter):
    """Without the ROS node around it. The test moves the robot, and says when Nav2 ends."""

    now, own_pose = 0.0, None  # these are properties of the real one

    def __init__(self, roads: Roads, traffic: Traffic) -> None:
        self.robot, self.roads, self.home, self.traffic = "amr1", roads, roads.homes["amr1"], traffic
        self.point, self.zones, self.load, self.job, self.next_job, self.answer = None, [], None, None, None, None
        self.going_home = self.out_of_order = False
        self.poses, self.faults, self.sent = deque([(0, 0, 0, 0)]), [], []
        self.navigator = SimpleNamespace(
            limit_publisher=SimpleNamespace(publish=lambda message: None), goal=None, close_since=None,
            hesitates=lambda pose: False, cancel=lambda: None, is_ready=lambda: True,
        )  # fmt: skip
        self.through = SimpleNamespace(send_goal_async=self.send)
        self.fault_publisher = SimpleNamespace(publish=lambda message: self.faults.append(message.data))

    def say(self, status: str) -> None:
        pass

    def move(self, *_) -> None:
        pass

    def pause(self, duration: float):
        yield

    def ask(self, zone: str, reserve: bool):
        if reserve:
            return self.traffic.reserve(self.robot, zone)
        self.traffic.release(self.robot, zone)
        return True
        yield  # so this is a generator, as the real one

    def send(self, request):
        names = {(point.x, point.y): point.name for point in self.roads.points}
        self.sent.append([names[pose.pose.position.x, pose.pose.position.y] for pose in request.poses])
        self.nav2 = Answer(None, ready=False)
        return Answer(SimpleNamespace(accepted=True, get_result_async=lambda: self.nav2))

    def stand_at(self, name: str) -> None:
        point = self.roads.points[self.roads.names.index(name)]
        self.own_pose = np.array([point.x, point.y, 0.0])

    def nav2_ends(self, status: int) -> None:
        self.nav2.set_result(SimpleNamespace(status=status))


@pytest.fixture
def robot():
    roads = Roads.load(PACKAGE / "config" / "warehouse.yaml")
    return Robot(roads, Traffic(roads.zones))


def steps(job, count: int = 5) -> None:
    for _ in range(count):
        next(job)


def start_at_stock(robot):
    """On its way from stock over line2 to line1. These are three zones."""
    robot.point = "stock"
    robot.stand_at("stock")
    assert robot.traffic.reserve("amr1", "east")
    robot.zones = ["east"]
    job = robot.follow("line1", transporter_node.LOADED)
    steps(job)
    assert robot.sent == [["line2", "line1"]]
    return job


def test_a_second_try_does_not_go_back(robot):
    job = start_at_stock(robot)
    for name in ("line2", "line1"):
        robot.stand_at(name)
        steps(job)
    assert robot.zones == ["line1"]
    assert robot.traffic.reserve("amr2", "line2")  # another robot has followed

    robot.nav2_ends(GoalStatus.STATUS_ABORTED)
    steps(job)
    assert robot.sent[1:] == [["line1"]]
    robot.nav2_ends(GoalStatus.STATUS_SUCCEEDED)
    with pytest.raises(StopIteration):
        steps(job)
    assert robot.point == "line1" and robot.zones == ["line1"]


def test_a_second_try_goes_on_with_the_next_point(robot):
    job = start_at_stock(robot)
    robot.stand_at("line2")
    steps(job)
    robot.nav2_ends(GoalStatus.STATUS_ABORTED)
    steps(job)
    assert robot.sent[1:] == [["line1"]]
    assert set(robot.zones) == {"line2", "line1"}


def test_a_second_try_from_the_start_has_all_points(robot):
    job = start_at_stock(robot)
    robot.nav2_ends(GoalStatus.STATUS_ABORTED)
    steps(job)
    assert robot.sent[1:] == [["line2", "line1"]]


def test_it_gives_up_after_three_tries(robot):
    job = start_at_stock(robot)
    for _ in range(2):
        robot.nav2_ends(GoalStatus.STATUS_ABORTED)
        steps(job)
    robot.nav2_ends(GoalStatus.STATUS_ABORTED)
    with pytest.raises(transporter_node.JobFailed):
        steps(job)
    assert len(robot.sent) == 3


def test_a_failure_on_the_way_home_answers_the_waiting_order(robot):
    robot.going_home, robot.answer, robot.next_job = True, Answer(None, ready=False), iter(())
    robot.finish(False, "failed: Nav2 found no way")
    assert robot.answer.done() and robot.answer.result() == "failed: Nav2 found no way"
    assert robot.next_job is None and robot.out_of_order and robot.faults == [True]


def test_back_into_service(robot):
    def call():
        return robot.on_return(None, SimpleNamespace(success=False, message=""))

    assert not call().success  # nothing is wrong with it
    robot.finish(False, "failed: something is in the way")
    robot.point, robot.zones, robot.load = "line1", ["line1"], np.zeros(3)
    robot.footprint = transporter_node.SHELF_SIZE
    assert robot.traffic.reserve("amr1", "line1")
    assert robot.traffic.reserve("amr2", "aisle") and not robot.traffic.reserve("amr1", "aisle")

    robot.stand_at("line1")
    assert "home" in call().message and robot.job is None

    robot.own_pose = np.array(robot.home.pose)
    assert call().success and not call().success  # once is enough
    while robot.job is not None:
        robot.tick()
    assert robot.faults == [True, False] and not robot.out_of_order
    assert robot.point is None and robot.zones == [] and robot.load is None
    assert robot.footprint == transporter_node.ROBOT_SIZE
    robot.traffic.release("amr2", "aisle")
    assert robot.traffic.reserve("amr2", "aisle") and robot.traffic.reserve("amr2", "line1")  # it does not queue either


class Client:
    """The connection from the fleet to one robot."""

    def __init__(self) -> None:
        self.accepts, self.orders = True, []

    def server_is_ready(self) -> bool:
        return True

    def send_goal_async(self, goal, feedback_callback):
        self.feedback = lambda phase: feedback_callback(SimpleNamespace(feedback=MoveShelf.Feedback(phase=phase)))
        self.orders.append((goal.source, goal.goal))
        self.result = Answer(None, ready=False)
        return Answer(SimpleNamespace(accepted=self.accepts, get_result_async=lambda: self.result))

    def ends(self, status: int) -> None:
        self.result.set_result(SimpleNamespace(status=status, result=MoveShelf.Result()))


class Fleet(fleet_node.Fleet):
    """Without the ROS node around it."""

    def __init__(self) -> None:
        roads = Roads.load(PACKAGE / "config" / "warehouse.yaml")
        self.scheduler, self.measured = Scheduler(roads, {"stock1": "a", "stock2": "b"}), {}
        self.robots = {name: Client() for name in roads.homes}
        self.shelf_publisher = SimpleNamespace(publish=lambda message: None)

    def get_logger(self):
        return SimpleNamespace(**dict.fromkeys(("info", "warning", "error"), lambda text: None))

    def order(self, source: str, goal: str) -> Answer:
        """Returns the answer that the behavior tree will get."""
        answer = Answer(None, ready=False)
        self.scheduler.add(source, goal, (SimpleNamespace(publish_feedback=lambda message: None), answer))
        self.assign()
        return answer


@pytest.fixture
def fleet():
    return Fleet()


def test_the_other_robot_takes_over_on_the_way(fleet):
    answer = fleet.order("stock1", "line1")
    amr1, amr2 = fleet.robots.values()
    amr1.feedback("driving to stock1")
    amr1.ends(GoalStatus.STATUS_ABORTED)
    fleet.on_out_of_order("amr1", True)
    fleet.assign()
    assert amr2.orders == [("stock1", "line1")] and not answer.done()
    for phase in ("looking for the legs of the shelf", "picked up"):
        amr2.feedback(phase)
    amr2.ends(GoalStatus.STATUS_SUCCEEDED)
    assert answer.result().error.value == 0
    assert fleet.scheduler.shelves == {"line1": "a", "stock2": "b"}


def test_nobody_takes_over_at_the_shelf(fleet):
    answer = fleet.order("stock1", "line1")
    amr1, amr2 = fleet.robots.values()
    amr1.feedback("looking for the legs of the shelf")
    amr1.ends(GoalStatus.STATUS_ABORTED)
    fleet.assign()
    assert answer.done() and amr2.orders == []


def test_an_order_does_not_fail_because_a_robot_says_no(fleet):
    amr1, amr2 = fleet.robots.values()
    amr1.accepts = False  # it is out of order, but the fleet does not know that yet
    answer = fleet.order("stock1", "line1")
    assert amr1.orders and not answer.done()
    fleet.on_out_of_order("amr1", True)
    fleet.assign()
    assert amr2.orders == [("stock1", "line1")]

    amr1.accepts = True
    fleet.on_out_of_order("amr1", False)
    fleet.order("stock2", "line2")
    assert amr1.orders[-1] == ("stock2", "line2")
