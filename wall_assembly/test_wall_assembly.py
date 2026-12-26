import numpy as np
import pytest
from env import HEIGHT_ERROR, TASKS, NutTask, RodTask
from evaluate import Blind
from record import practice_one
from scene import FIXER, INSERTER, nut_in_tray, rod_in_tray
from world import World


@pytest.fixture(scope="module")
def tasks():
    return {name: task(seed=5) for name, task in TASKS.items()}


@pytest.fixture(params=TASKS)
def task(request, tasks):
    return tasks[request.param]


def bring(task, beside=0.0):
    """Moves the part to its goal, or next to it, as a program that knows where the goal is"""
    for _ in range(100):
        away = task.real_goal + [beside, 0, 0] - task.robot.from_base(task.front())
        aligned = np.hypot(away[0], away[2]) < 0.0012 or (task.kind == "rod" and away[1] < 0)
        action = np.array([away[0] * 0.5, 0.006 * aligned, away[2] * 0.5])
        if (yield from task.move(action)):
            return True
    return False


def held(task):
    """Where the part is in the gripper"""
    return task.robot.from_base(task.front()) - task.position


def test_gripper_holds_the_part_sideways(task):
    task.reset()
    before = held(task)
    task.world.run(task.robot.wait(3.0))
    assert np.abs(held(task) - before).max() < 0.0005


def test_robot_does_not_know_the_real_place_of_the_goal(task):
    errors = []
    for _ in range(30):
        task.reset()
        errors.append(np.abs(task.real_goal - task.expected_goal))
        assert np.abs(task.observe()[1][1:]).max() < 0.002  # the state says nothing about the error
    assert 0.010 < np.max(errors, axis=0)[0] < 0.032
    assert np.max(errors, axis=0)[2] < HEIGHT_ERROR + 0.001


def test_cameras_are_needed(task):
    task.reset()
    while abs((task.real_goal - task.expected_goal)[0]) < 0.006:
        task.reset()
    assert not any(task.step(Blind().act(task)) for _ in range(60))


def test_part_stops_when_it_misses(task):
    """and does not slide back through the fingers, however long the arm pushes"""
    task.reset()
    before = held(task)
    assert not task.touches()
    assert not task.world.run(bring(task, beside=0.030 if task.kind == "rod" else 0.006))[0]
    assert task.touches()
    assert (task.front() - task.goal())[1] < 0.003
    if task.kind == "rod":
        assert abs((held(task) - before)[1]) < 0.001
    else:
        assert held(task)[1] > -0.002  # it rests against the shoulder of the fingers


def test_demonstration_fits_the_training(task):
    demonstration = practice_one(task)
    assert demonstration
    assert np.asarray(demonstration.pictures).shape[1:] == (2, 128, 128, 3)
    assert len(demonstration.states) == len(demonstration.actions) == len(demonstration.pictures)


def test_nut_moves_only_when_it_is_turned(tasks):
    task = tasks["nut"]
    task.reset()
    assert task.world.run(bring(task))[0]
    before = task.thread.measure()[0]
    for _ in range(20):
        task.step(np.array([0, 0.01, 0]))
    assert abs(task.thread.measure()[0] - before) < 0.002
    assert task.world.run(task.screw_on())[0]
    depth, _, _ = task.thread.measure()
    assert depth > 0.05
    assert abs(depth - task.thread.ENTRY - task.thread.PITCH * task.thread.turns) < 0.004


def test_nut_stays_in_the_fingers_when_it_gets_tight(tasks):
    task = tasks["nut"]
    for beside in (-0.001, 0.0, 0.001):
        task.reset()
        assert task.world.run(bring(task, beside))[0]
        assert task.world.run(task.screw_on())[0]
        assert abs(task.front()[1]) < 0.0007  # it touches the wall, and is not pulled into it
        assert abs(held(task)[0]) < 0.001


def test_nut_gets_tight_on_a_crooked_rod(tasks):
    task = tasks["nut"]
    angle = 0
    while angle < 1.4:  # degrees
        task.reset()
        angle = np.degrees(task.thread.measure()[2])
    assert task.world.run(bring(task))[0]
    assert task.world.run(task.screw_on())[0]


def test_nut_beside_the_rod_does_not_get_tight(tasks):
    task = tasks["nut"]
    task.reset()
    task.world.run(bring(task, beside=0.004))
    assert not task.world.run(task.screw_on(longest=3.0))[0]


def test_both_robots_at_one_hole():
    """Robot 1 inserts a rod while robot 2 waits, then robot 2 screws a nut onto the same rod."""
    world = World((INSERTER, FIXER), parts=1)
    rods, nuts = RodTask(3, world), NutTask(4, world)
    rods.place_in_front(1)
    nuts.place_in_front(-2)
    world.fill_trays()
    world.run(rods.robot.wait(0.5))
    for task, place in ((rods, rod_in_tray(0)), (nuts, nut_in_tray(0))):
        assert np.linalg.norm(task.robot.from_base(world.data.body(task.part).xpos) - place) < 0.001

    def job(task):
        yield from task.drive_to(0)
        yield from task.take_part(0)
        assert np.linalg.norm(held(task)) < 0.006
        assert (yield from bring(task))

    world.run(job(rods))
    world.fix("rod_0")
    world.run(rods.let_go())
    world.run(rods.drive_to(2), job(nuts))  # at the same time
    assert world.run(nuts.screw_on())[0]
    world.run(nuts.let_go())
    turned = world.data.qpos[world.model.joint("fixer_spin").qposadr[0]] / np.pi
    assert turned > 20
    assert abs(turned - round(turned)) < 0.03  # the fingers are out of the way of the cameras again
    assert -0.002 < nuts.front()[1] < 0.001  # the nut stays at the wall
    assert rods.front()[1] > 0.03  # and the rod in it
