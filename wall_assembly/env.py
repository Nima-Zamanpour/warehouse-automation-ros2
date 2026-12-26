"""The two tasks that are learned: push a threaded rod into a hole, and put a nut onto the end of a rod.

The robot never parks exactly where it should, so it only knows roughly where the goal is. Whoever controls the arm, a
person or a network, sees two small cameras at the gripper and says ten times per second how far the part should move.
"""

import mujoco
import numpy as np
from robot import DOWN, FORWARD, READY, STEP
from robot_model import CAMERAS
from scene import (
    FIXER, HOLE_DEPTH, HOLE_HEIGHT, HOLES, INSERTER, NUT_HALF, NUT_TURN, PARKING, ROD_LENGTH, hole_position, nut_in_tray,
    rod_in_tray,
)  # fmt: skip
from world import Thread, World

PARKING_ERROR = np.array([0.015, 0.010, np.radians(1.0)])  # m along the wall, m towards the wall, angle
HEIGHT_ERROR = 0.008  # m, because the floor is not even and the holes are drilled by hand
START = 0.05  # m, the part starts this far from its goal
REACH = 0.08  # m, the part stays this close to where the goal should be
MAX_STEP = np.array([0.015, 0.010, 0.015])  # m, the longest action: along the wall, into the wall, up
LEASH = 0.006  # m, the target stays this close to the part
PRESS = 0.004  # m, and only this far ahead towards the wall. More would push the part back through the fingers.
PERIOD = 0.1  # s, between two actions
IMAGE = 128  # pixels
TRAY_POSE = np.array([1.5, -1.6, 1.9, 1.3, 1.5708, -1.7])  # the arm above the tray, as a start for the calculation


class Task:
    """What both tasks have in common. Points without another note are seen from the robot."""

    robot_name = kind = ""
    half = 0.0  # m, from the middle of the part to its front
    deepest = 0.0  # m, how far behind the goal the part can go
    tolerance = 0.0  # m, how exact the part must be in front of the goal
    above_tray = 0.0  # m, how much of the part looks out of the front of the gripper

    def __init__(self, seed: int = 0, world: World | None = None):
        self.rng = np.random.default_rng(seed)
        self.world = world or World((self.robot_name,))
        self.model, self.data = self.world.model, self.world.data
        self.robot = self.world.robots[self.robot_name]
        self.renderer = None
        self.hole, self.number, self.height_error = 0, 0, 0.0
        self.target = np.zeros(3)

    @property
    def part(self) -> str:
        return f"{self.kind}_{self.number}"

    # What is different

    def goal(self) -> np.ndarray:
        """Where the front of the part has to go, in the world. Only for tests: the robot does not know this."""
        raise NotImplementedError

    @property
    def expected_goal(self) -> np.ndarray:
        """Where the goal would be if the robot had parked exactly right on an even floor"""
        return np.array([-PARKING[0], -PARKING[1], HOLE_HEIGHT + self.height_error])

    def in_tray(self, number: int) -> np.ndarray:
        raise NotImplementedError

    def is_done(self) -> bool:
        raise NotImplementedError

    def touches(self) -> bool:
        """Whether the part touches what it could miss: the wall or the rod"""
        raise NotImplementedError

    # The start of a try: either at once, or by really driving there and taking a part

    def reset(self) -> None:
        """The robot has parked at any hole and already holds a part in front of the goal."""
        self.world.reset()
        self.hole, self.number = int(self.rng.integers(HOLES)), 0
        self._before_reset()
        robot = self.robot
        parking = self._parking_place()
        robot.place(parking, robot.solve(self._start(), FORWARD, READY))
        self.world.take_out(self.part)
        for side in ("left", "right"):
            self.data.qpos[self.model.joint(f"{robot.name}finger_{side}").qposadr[0]] = 0.001
        mujoco.mj_forward(self.model, self.data)
        self._put_into_gripper()
        robot.grip(True)
        self.world.run(robot.wait(0.3))
        self.target = self.position
        self._ready()

    def _before_reset(self) -> None: ...

    def _put_into_gripper(self) -> None:
        raise NotImplementedError

    def _ready(self) -> None: ...

    def place_in_front(self, hole: float) -> None:
        self.robot.place([hole_position(hole)[0] + PARKING[0], PARKING[1], 0], READY)
        self.robot.grip(False)

    def drive_to(self, hole: int):
        self.hole = hole
        yield from self.robot.drive(self._parking_place())

    def take_part(self, number: int):
        """A fixed program: the tray moves with the robot, so its place is always known exactly."""
        robot, self.number = self.robot, number
        low = self.in_tray(number) - [0, 0, self.half]  # the lower end becomes the front
        above = robot.solve(low + [0, 0, 0.14], DOWN, TRAY_POSE)
        robot.grip(False)
        yield from robot.move_joints(above, 1.6)
        yield from robot.move_straight(low + [0, 0, self.above_tray], DOWN, 1.0)
        robot.grip(True)
        yield from robot.wait(0.4)
        self.world.take_out(self.part)
        yield from robot.move_straight(low + [0, 0, 0.14], DOWN, 0.8)
        yield from robot.move_joints(robot.solve(self._start(), FORWARD, READY), 1.8)
        yield from robot.wait(0.3)
        self.target = self.position
        self._ready()

    def let_go(self):
        robot = self.robot
        robot.grip(False)
        yield from robot.wait(0.4)
        yield from robot.move_straight(robot.tip_position - [0, 0.12, 0], FORWARD, 0.8)
        yield from robot.move_joints(READY, 0.8)

    # The try itself

    def step(self, action: np.ndarray) -> bool:
        """Move the part by an action (m). Returns whether it is where it should be."""
        return self.world.run(self.move(action))[0]

    def move(self, action: np.ndarray):
        start, position = self.target.copy(), self.position
        goal = start + np.clip(action, -MAX_STEP, MAX_STEP)
        expected = self.expected_goal
        goal = np.clip(goal, expected - [REACH, 0.12, REACH], expected + [REACH, self.deepest + 0.015, REACH])
        goal = position + np.clip(goal - position, -LEASH - MAX_STEP, LEASH + MAX_STEP)
        parts = round(PERIOD / STEP)
        for i in range(1, parts + 1):
            self.target = start + (goal - start) * i / parts
            self.target[1] = min(self.target[1], self.position[1] + PRESS)
            self.robot.aim(self.robot.solve(self.target, FORWARD, self.robot.angles, rounds=3, strict=False))
            yield
        self.target = self.position + np.clip(self.target - self.position, -LEASH, LEASH)
        return self.is_done()

    @property
    def position(self) -> np.ndarray:
        """Where the front of the part should be, calculated from the angles of the arm"""
        return self.robot.tip_position

    @property
    def real_goal(self) -> np.ndarray:
        return self.robot.from_base(self.goal())

    def front(self) -> np.ndarray:
        """Where the front of the part really is, in the world"""
        part = self.data.body(self.part)
        return part.xpos + part.xmat.reshape(3, 3)[:, 2] * self.half

    def is_lost(self) -> bool:
        """The part has fallen out of the gripper."""
        return bool(np.linalg.norm(self.robot.from_base(self.front()) - self.position) > 0.03)

    def observe(self) -> tuple[np.ndarray, np.ndarray]:
        """The pictures of both cameras (2, IMAGE, IMAGE, 3), and the state: how far the part is from where the goal
        should be, and how far the arm is behind its target, which grows if the part presses against something."""
        if self.renderer is None:
            self.renderer = mujoco.Renderer(self.model, IMAGE, IMAGE)
        pictures = []
        for camera in CAMERAS:
            self.renderer.update_scene(self.data, self.robot.name + camera)
            pictures.append(self.renderer.render().copy())
        position = self.position
        state = np.append(position[1] - self.expected_goal[1], self.target - position)
        return np.stack(pictures), state.astype(np.float32)

    def _parking_place(self) -> np.ndarray:
        self.height_error = self.rng.uniform(-HEIGHT_ERROR, HEIGHT_ERROR)
        right = np.array([hole_position(self.hole)[0] + PARKING[0], PARKING[1], 0.0])
        return right + self.rng.uniform(-PARKING_ERROR, PARKING_ERROR)

    def _start(self) -> np.ndarray:
        return self.expected_goal + [0, -START, 0]

    def _touching(self, one: int, other: int) -> bool:
        bodies = self.model.geom_bodyid[self.data.contact.geom[: self.data.ncon]]
        return bool(((bodies == one).any(axis=1) & (bodies == other).any(axis=1)).any())


class RodTask(Task):
    """Push a rod into a hole."""

    robot_name, kind = INSERTER, "rod"
    half, deepest, tolerance, above_tray = ROD_LENGTH / 2, HOLE_DEPTH, 0.0018, 0.002
    INSERTED = 0.038  # m, the rod is in if its tip is this deep

    def goal(self) -> np.ndarray:
        return hole_position(self.hole)

    def in_tray(self, number: int) -> np.ndarray:
        return rod_in_tray(number)

    def is_done(self) -> bool:
        x, y, z = self.front() - self.goal()
        return bool(np.hypot(x, z) < 0.004 and y > self.INSERTED)

    def touches(self) -> bool:
        return self._touching(self.model.body(self.part).id, 0)

    def _put_into_gripper(self) -> None:
        into = self.data.site_xmat[self.robot.tip].reshape(3, 3)
        further = self.rng.uniform(0, 0.005) - self.half  # it is never held in exactly the same way
        self.world.put(self.part, self.data.site_xpos[self.robot.tip] + into[:, 2] * further, into)


class NutTask(Task):
    """Put a nut onto the end of a rod. After that, a program turns it until it is tight."""

    robot_name, kind = FIXER, "nut"
    half, deepest, tolerance = NUT_HALF, 0.01, 0.0012
    STANDS_OUT = ROD_LENGTH - 0.043  # m, how far a rod normally looks out of the wall
    SPEED = 2.5  # turns per second
    LIGHT = 0.001  # m, how far the target stays ahead of the arm, so it presses lightly

    thread: Thread | None = None

    @property
    def rod(self) -> str:
        return f"rod_{self.hole}" if self.world.parts > 1 else "rod_0"

    def goal(self) -> np.ndarray:
        rod = self.data.body(self.rod)
        return rod.xpos - rod.xmat.reshape(3, 3)[:, 2] * ROD_LENGTH / 2

    @property
    def expected_goal(self) -> np.ndarray:
        return super().expected_goal - [0, self.STANDS_OUT, 0]

    def in_tray(self, number: int) -> np.ndarray:
        return nut_in_tray(number)

    def is_done(self) -> bool:
        """The rod is so far in the nut that the thread can begin."""
        depth, beside, angle = self.thread.measure()
        return bool(0.8 * Thread.ENTRY < depth < 0.02 and beside < Thread.CROOKED[0] and angle < Thread.CROOKED[1])

    def touches(self) -> bool:
        return self._touching(self.model.body(self.part).id, self.model.body(self.rod).id)

    def _before_reset(self) -> None:
        """A rod is already in the hole, never exactly straight and never equally deep, as robot 1 leaves them."""
        yaw, down = np.radians(self.rng.uniform([-1.6, -0.2], [1.6, 0.9]))
        beside = self.rng.uniform(-0.0007, 0.0007, 2)
        axis = np.array([-np.sin(yaw), np.cos(yaw), -np.tan(down)])
        axis /= np.linalg.norm(axis)
        right = np.array([np.cos(yaw), np.sin(yaw), 0])
        turned = np.stack([right, np.cross(axis, right), axis], axis=1)
        tip = hole_position(self.hole) + [beside[0], 0, beside[1]] + axis * self.rng.uniform(0.038, 0.047)
        self.world.put(self.rod, tip - axis * ROD_LENGTH / 2, turned)
        self.world.fix(self.rod)

    def _put_into_gripper(self) -> None:
        into = self.data.site_xmat[self.robot.tip].reshape(3, 3)
        c, s = np.cos(NUT_TURN), np.sin(NUT_TURN)
        turned = into @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])  # its corners fit into the fingers
        further = self.rng.uniform(-0.001, 0.0025) - self.half  # it moves a little while the arm swings
        self.world.put(self.part, self.data.site_xpos[self.robot.tip] + into[:, 2] * further, turned)

    def _ready(self) -> None:
        self.thread = Thread(self.world, self.part, self.rod)
        self.world.threads[:] = [self.thread]

    def screw_on(self, longest: float = 14.0):
        """Turns the nut and follows it with the arm until the motor cannot turn it any more. Returns whether it is
        tight at the wall."""
        robot, motor = self.robot, self.model.actuator(f"{self.robot.name}spin").id
        spin = self.model.joint(f"{self.robot.name}spin").qposadr[0]
        # The arm may still push sideways from the last action. It stops that first, or the nut would be squeezed.
        self.target = self.position
        for i in range(round(longest / STEP)):
            speed = self.SPEED * min(1.0, i * STEP / 0.5)  # starts gently
            self.data.ctrl[motor] += 2 * np.pi * speed * STEP
            # The arm follows the nut and always presses lightly, or the nut could slip off before the thread catches
            self.target[1] = self.position[1] + self.LIGHT
            robot.aim(robot.solve(self.target, FORWARD, robot.angles, rounds=3, strict=False))
            yield
            if self.data.ctrl[motor] - self.data.qpos[spin] > 2.0:  # rad behind: it does not turn any more
                break
        self.data.ctrl[motor] = self.data.qpos[spin]
        yield from robot.wait(0.2)
        tight = self.is_tight()
        if tight:
            self.world.fix(self.part)
        self.world.threads.clear()
        self.data.xfrc_applied[:] = 0
        return tight

    def let_go(self):
        """Also turns the fingers back. Otherwise one of them could hide the next rod from a camera."""
        yield from super().let_go()
        spin = f"{self.robot.name}spin"
        now = self.data.qpos[self.model.joint(spin).qposadr[0]]
        back = np.pi * round(now / np.pi)  # both fingers look the same, so half a turn is enough
        for part in np.linspace(0, 1, round(0.5 / STEP)):
            self.data.ctrl[self.model.actuator(spin).id] = now + part * (back - now)
            yield

    def is_tight(self) -> bool:
        return bool(abs(self.front()[1]) < 0.002 and self.thread.turns > 1)


TASKS = {"rod": RodTask, "nut": NutTask}
