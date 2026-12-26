"""The simulation with one or two robots, and what the thread between a nut and a rod does."""

import mujoco
import numpy as np
from robot import STEP, Robot
from scene import FIXER, INSERTER, NUT_HALF, PARKING, ROD_LENGTH, build, nut_in_tray, rod_in_tray


class World:
    def __init__(self, robots: tuple[str, ...] = (INSERTER,), parts: int = 1):
        self.model, joints = build(robots, parts)
        self.data = mujoco.MjData(self.model)
        self.robots = {name: Robot(self.model, self.data, name, joints) for name in robots}
        self.parts, self.on_step = parts, None
        self.threads: list[Thread] = []
        self.reset()

    def reset(self) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.threads.clear()
        self.model.eq_data[:] = self._first_eq_data = getattr(self, "_first_eq_data", self.model.eq_data.copy())

    def run(self, *programs) -> list:
        """Runs motions at the same time until all have ended, and returns their results."""
        results, running = [None] * len(programs), dict(enumerate(programs))
        while running:
            for i, program in list(running.items()):
                try:
                    next(program)
                except StopIteration as end:
                    results[i] = end.value
                    del running[i]
            if running:
                self.tick()
        return results

    def tick(self) -> None:
        count = round(STEP / self.model.opt.timestep)
        if self.threads:
            for _ in range(count):
                for thread in self.threads:
                    thread.push()
                mujoco.mj_step(self.model, self.data)
        else:
            mujoco.mj_step(self.model, self.data, count)
        if self.on_step:
            self.on_step()

    # Parts

    def put(self, part: str, position, turned) -> None:
        """Turned: a rotation matrix or a quaternion"""
        turned = np.array(turned, float)
        if turned.size == 9:
            quat = np.empty(4)
            mujoco.mju_mat2Quat(quat, turned.ravel())
            turned = quat
        address = self.model.jnt_qposadr[self.model.body(part).jntadr[0]]
        self.data.qpos[address : address + 7] = [*position, *turned]

    def fill_trays(self) -> None:
        """Puts every part where a tray holds it"""
        for robot, kind, place in ((INSERTER, "rod", rod_in_tray), (FIXER, "nut", nut_in_tray)):
            if robot in self.robots:
                x, y, _ = self.robots[robot].base
                for i in range(self.parts):
                    turned = self.model.eq_data[self.model.equality(f"tray_{kind}_{i}").id][6:10]
                    self.put(f"{kind}_{i}", place(i) + [x, y, 0], turned)
        for i in range(self.parts):
            if INSERTER not in self.robots:
                self.put(f"rod_{i}", [PARKING[0] - 2 + 0.1 * i, PARKING[1] - 1, ROD_LENGTH / 2], [1, 0, 0, 0])
        mujoco.mj_forward(self.model, self.data)

    def take_out(self, part: str) -> None:
        self.data.eq_active[self.model.equality(f"tray_{part}").id] = 0

    def fix(self, part: str) -> None:
        """Holds a part exactly where it is: a rod by the mortar in its hole, a nut because it is tight"""
        mujoco.mj_kinematics(self.model, self.data)
        number, body = self.model.equality(f"fix_{part}").id, self.data.body(part)
        self.model.eq_data[number][3:6], self.model.eq_data[number][6:10] = body.xpos, body.xquat
        self.data.eq_active[number] = 1


class Thread:
    """MuJoCo has no threads, so this calculates what one would do: the nut moves forward along the rod only as far as it
    is turned. If it sits crooked, turning does not help. A stop in the nut blocks the rod, and a force pulls it."""

    PITCH = 0.003  # m for each turn, as M24
    ENTRY = 0.004  # m, a nut goes this far onto a rod before the thread begins
    CROOKED = np.array([0.0015, np.radians(5)])  # m beside the middle, angle
    STIFFNESS, DAMPING, STRONGEST = 3e4, 60.0, 600.0  # N/m, Ns/m, N
    FRICTION = 0.0045  # Nm for each N. Therefore the nut gets hard to turn when it presses against the wall.

    def __init__(self, world: World, nut: str, rod: str):
        self.model, self.data = world.model, world.data
        self.nut, self.rod = self.model.body(nut).id, self.model.body(rod).id
        self.stop = self.model.geom(f"{nut}_stop").id
        self.turns, self.force = 0.0, 0.0
        self._move_stop()

    def _move_stop(self) -> None:
        self.model.geom_pos[self.stop, 2] = (
            NUT_HALF - self.ENTRY - self.PITCH * self.turns - 0.002
        )  # half its thickness

    def measure(self) -> tuple[float, float, float]:
        """How deep the rod is in the nut (m), how far beside its middle (m), and the angle between both"""
        data = self.data
        turned = data.xmat[self.nut].reshape(3, 3)
        axis = data.xmat[self.rod].reshape(3, 3)[:, 2]
        end = turned.T @ (data.xpos[self.rod] - axis * ROD_LENGTH / 2 - data.xpos[self.nut])  # seen from the nut
        axis = turned.T @ axis
        # Beside: in the middle of the nut. The end of a crooked rod is further away the deeper the rod is in the nut.
        point = end + axis * max(0.0, -end[2]) / axis[2]
        return NUT_HALF - end[2], np.hypot(*point[:2]), np.arccos(np.clip(axis[2], -1, 1))

    def push(self) -> None:
        data, model = self.data, self.model
        depth, beside, angle = self.measure()
        data.xfrc_applied[self.nut] = 0
        self.force = 0.0
        if depth < 0 or beside > 0.004:  # the rod is not in the nut
            self.turns = 0.0
            self._move_stop()
            return
        axis = data.xmat[self.nut].reshape(3, 3)[:, 2]
        speed = np.empty(6)
        mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, self.nut, speed, 0)
        turning, moving = speed[:3] @ axis, speed[3:] @ axis
        if depth > 0.8 * self.ENTRY and (np.array([beside, angle]) < self.CROOKED).all():
            self.turns = max(0.0, self.turns + turning * model.opt.timestep / (2 * np.pi))
            self._move_stop()
        missing = self.ENTRY + self.PITCH * self.turns - depth
        if missing > 0 and self.turns > 0.2:
            self.force = np.clip(self.STIFFNESS * missing - self.DAMPING * moving, 0, self.STRONGEST)
            data.xfrc_applied[self.nut, :3] = self.force * axis
            data.xfrc_applied[self.nut, 3:] = -self.FRICTION * abs(self.force) * np.tanh(turning / 0.5) * axis
