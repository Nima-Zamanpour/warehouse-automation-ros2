"""Moves a robot: its platform, its arm and its gripper. All goals for the arm are seen from the platform.

Every motion is a generator: it sets the motors, and each ``yield`` lets the simulation run for one STEP. So the motions
of two robots can run at the same time (see World.run).
"""

import mujoco
import numpy as np

STEP = 0.02  # s, between two commands
OPEN, CLOSED = 0.022, -0.004  # m
# Directions of the flange (its x, y and z axis in the columns)
FORWARD = np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]])  # a held part points into the wall
DOWN = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])
READY = np.array([0.0, -1.9, 2.2, -0.3, 1.5708, 0.0])


class Robot:
    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData, name: str, joints: list[str]):
        self.model, self.data, self.name = model, data, name
        self.plan = mujoco.MjData(model)  # to calculate with, without moving the real robot
        arm = [model.joint(f"{name}arm_{joint}") for joint in joints]
        self.qpos, self.dofs = [joint.qposadr[0] for joint in arm], [joint.dofadr[0] for joint in arm]
        self.motors = [model.actuator(f"{name}arm_{joint}").id for joint in joints]
        self.fingers = [model.actuator(f"{name}finger_{side}").id for side in ("left", "right")]
        self.wheels = [model.actuator(f"{name}base_{way}").id for way in ("x", "y", "yaw")]
        self.place_qpos = [model.joint(f"{name}base_{way}").qposadr[0] for way in ("x", "y", "yaw")]
        self.tip = model.site(f"{name}tip").id
        self.angles = READY.copy()

    # Where things are

    @property
    def base(self) -> np.ndarray:
        """x, y and yaw"""
        return self.data.qpos[self.place_qpos].copy()

    def from_base(self, point) -> np.ndarray:
        """A point in the world, seen from the platform"""
        x, y, yaw = self.base
        c, s = np.cos(yaw), np.sin(yaw)
        dx, dy = point[0] - x, point[1] - y
        return np.array([c * dx + s * dy, -s * dx + c * dy, point[2]])

    @property
    def tip_position(self) -> np.ndarray:
        """Where the front of a held part should be, seen from the platform"""
        return self.from_base(self.data.site_xpos[self.tip])

    # Commands without waiting

    def place(self, base, angles) -> None:
        """Puts the robot somewhere without driving"""
        self.data.qpos[self.place_qpos], self.data.qpos[self.qpos] = base, angles
        self.data.ctrl[self.wheels] = base
        self.aim(angles)

    def aim(self, angles) -> None:
        self.angles = np.array(angles)
        self.data.ctrl[self.motors] = -self.model.actuator_biasprm[self.motors, 1] * self.angles  # stiffness * angle

    def grip(self, closed: bool) -> None:
        self.data.ctrl[self.fingers] = CLOSED if closed else OPEN

    # Motions

    def wait(self, seconds: float):
        for _ in range(round(seconds / STEP)):
            yield

    def drive(self, goal, speed: float = 0.35):
        start = self.data.ctrl[self.wheels].copy()
        way = np.array(goal) - start
        for part in _smooth(max(1.0, 1.9 * np.hypot(*way[:2]) / speed)):
            self.data.ctrl[self.wheels] = start + part * way
            yield

    def move_joints(self, goal, seconds: float):
        start = self.angles.copy()
        for part in _smooth(seconds):
            self.aim(start + part * (np.array(goal) - start))
            yield

    def move_straight(self, goal, direction, seconds: float):
        start = self.forward_kinematics(self.angles)
        for part in _smooth(seconds):
            self.aim(self.solve(start + part * (np.array(goal) - start), direction, self.angles, rounds=10))
            yield

    # Calculations

    def forward_kinematics(self, angles) -> np.ndarray:
        self.plan.qpos[self.place_qpos], self.plan.qpos[self.qpos] = 0, angles
        mujoco.mj_kinematics(self.model, self.plan)
        return self.plan.site_xpos[self.tip].copy()

    def solve(self, position, direction, start, rounds: int = 200, strict: bool = True) -> np.ndarray:
        """Joint angles that put the tip at a position, seen from the platform. Newton's method."""
        model, plan, angles = self.model, self.plan, np.array(start)
        plan.qpos[self.place_qpos] = 0
        jacobian = np.zeros((6, model.nv))
        turn, rotation = np.empty(4), np.empty(3)
        for _ in range(rounds):
            plan.qpos[self.qpos] = angles
            mujoco.mj_kinematics(model, plan)
            mujoco.mj_comPos(model, plan)
            mujoco.mju_mat2Quat(turn, (direction @ plan.site_xmat[self.tip].reshape(3, 3).T).ravel())
            mujoco.mju_quat2Vel(rotation, turn, 1.0)
            error = np.concatenate([position - plan.site_xpos[self.tip], rotation])
            if np.abs(error).max() < 1e-5:
                return angles
            mujoco.mj_jacSite(model, plan, jacobian[:3], jacobian[3:], self.tip)
            j = jacobian[:, self.dofs]
            step = j.T @ np.linalg.solve(j @ j.T + 1e-5 * np.eye(6), error)
            angles += step * min(1.0, 0.3 / np.abs(step).max())
        if strict and np.abs(error).max() > 2e-3:
            raise ValueError(f"The arm cannot reach {np.round(position, 3)}")
        return angles


def _smooth(seconds: float) -> np.ndarray:
    """From 0 to 1, slow at both ends"""
    t = np.linspace(0, 1, max(2, round(seconds / STEP) + 1))[1:]
    return t**3 * (10 - 15 * t + 6 * t**2)
