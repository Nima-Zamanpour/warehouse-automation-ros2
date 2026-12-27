"""One UR5e with its gripper: moves, feels forces and gives in, as the force mode of the real arm.

Every motion is a generator. Each ``yield`` lets the simulation run for one STEP, so both arms can work at the same time.
"""

import mujoco
import numpy as np

STEP = 0.004  # s, between two commands
JOINT_SPEED = 1.6  # rad/s, half of what a UR5e can do
FORCE_SPEED = 0.03  # m/s, the fastest motion while it feels its way
TURN_SPEED = np.pi  # rad/s of the last joint, its real limit
SOFTNESS = 400.0  # N s/m: how fast the arm gives in to a force
SPRING = 1000.0  # N/m: how strongly it holds its place sideways while it screws
OPEN, CLOSED = 0, 255


class Arm:
    def __init__(self, m, d, side, names, random):
        self.m, self.d, self.side, self.random = m, d, side, random
        self.plan = mujoco.MjData(m)
        joints = [m.joint(side + n) for n in names]
        self.qpos, self.dofs = [j.qposadr[0] for j in joints], [j.dofadr[0] for j in joints]
        self.motors = [m.actuator(side + n).id for n in names]
        self.fingers = m.actuator(side + "gripper_fingers_actuator").id
        self.driver = m.joint(side + "gripper_right_driver_joint").qposadr[0]
        self.site = m.site(side + "grip").id
        self.sensor = [m.sensor(side + k).adr[0] for k in ("force", "torque")]
        self.angles = d.qpos[self.qpos].copy()
        self.bias = random.normal(0, [1.0] * 3 + [0.03] * 3)  # what is left after setting the sensor to zero
        self.felt = np.zeros(6)
        self.most = np.zeros(2)  # the largest force and torque of this job

    # Commands without waiting

    def aim(self, angles):
        self.angles = np.array(angles)
        self.d.ctrl[self.motors] = -self.m.actuator_biasprm[self.motors, 1] * self.angles

    def feel(self):
        """Force and torque of the surroundings on the tool, in directions of the world. Noise as in the real sensor."""
        frame = self.d.site(self.side + "wrist").xmat.reshape(3, 3)
        raw = -np.concatenate([self.d.sensordata[a : a + 3] for a in self.sensor])
        self.most = np.maximum(self.most, [np.linalg.norm(raw[:3]), np.linalg.norm(raw[3:])])
        raw += self.bias + self.random.normal(0, [1.0] * 3 + [0.03] * 3)
        self.felt += 0.15 * (raw - self.felt)
        return frame @ self.felt[:3], frame @ self.felt[3:]

    def pose(self, angles=None):
        """Place, orientation and Jacobian of the point between the finger pads for the commanded angles"""
        m, p = self.m, self.plan
        p.qpos[self.qpos] = self.angles if angles is None else angles
        mujoco.mj_kinematics(m, p)
        mujoco.mj_comPos(m, p)
        jac = np.zeros((6, m.nv))
        mujoco.mj_jacSite(m, p, jac[:3], jac[3:], self.site)
        return p.site_xpos[self.site].copy(), p.site_xmat[self.site].reshape(3, 3).copy(), jac[:, self.dofs]

    def drift(self, velocity, turning):
        """moves for one STEP with a velocity (m/s) and a turning speed (rad/s) of the gripper"""
        jac = self.pose()[2]
        speed = jac.T @ np.linalg.solve(jac @ jac.T + 1e-5 * np.eye(6), np.r_[velocity, turning])
        speed *= min(1, np.pi / max(1e-9, abs(speed).max()))
        self.aim(self.angles + speed * STEP)

    def error(self, place, frame):
        """Way and turn that are left to a pose"""
        p, r, _ = self.pose()
        q, w = np.empty(4), np.empty(3)
        mujoco.mju_mat2Quat(q, (frame @ r.T).ravel())
        mujoco.mju_quat2Vel(w, q, 1.0)
        return place - p, w

    # Motions

    def wait(self, seconds):
        for _ in range(round(seconds / STEP)):
            self.feel()
            yield

    def zero(self):
        """sets the force sensor to zero while nothing touches the tool"""
        yield from self.wait(0.1)
        rest = np.zeros(6)
        for _ in range(50):
            self.felt[:] = 0
            self.feel()
            rest += self.felt / 0.15 / 50
            yield
        self.bias -= rest

    def grip(self, closed, seconds=0.5):
        start, goal = self.d.ctrl[self.fingers], CLOSED if closed else OPEN
        for i in range(round(seconds / STEP)):
            self.d.ctrl[self.fingers] = start + (goal - start) * min(1, 1.6 * i * STEP / seconds)
            self.feel()
            yield

    @property
    def width(self):
        """how closed the fingers are, from 0 to 0.8. The real gripper reports it too"""
        return self.d.qpos[self.driver]

    def move_joints(self, goal, speed=1.0):
        """`speed` is the highest one of the hand, in m/s"""
        start, goal = self.angles.copy(), np.array(goal)
        way = [self.pose(start + t * (goal - start))[0] for t in np.linspace(0, 1, 30)]
        fastest = 29 * np.linalg.norm(np.diff(way, axis=0), axis=1).max()
        seconds = max(0.4, 1.9 * abs(goal - start).max() / JOINT_SPEED, 1.9 * fastest / speed)
        for part in smooth(seconds):
            self.aim(start + part * (goal - start))
            self.feel()
            yield

    def move_straight(self, place, frame, speed=0.12):
        start, now, _ = self.pose()
        whole, q, r = self.error(place, frame)[1], np.empty(4), np.empty(9)
        angle = np.linalg.norm(whole)
        for part in smooth(max(0.4, 1.9 * np.linalg.norm(place - start) / speed, 1.9 * angle / 0.5)):
            mujoco.mju_axisAngle2Quat(q, whole / max(angle, 1e-9), part * angle)
            mujoco.mju_quat2Mat(r, q)
            way, turn = self.error(start + part * (place - start), r.reshape(3, 3) @ now)
            self.drift(8 * way, 8 * turn)
            self.feel()
            yield

    # Calculations

    def solve(self, place, frame, start):
        """Joint angles for a pose, or None"""
        angles = np.array(start, float)
        for _ in range(150):
            p, r, jac = self.pose(angles)
            q, w = np.empty(4), np.empty(3)
            mujoco.mju_mat2Quat(q, (frame @ r.T).ravel())
            mujoco.mju_quat2Vel(w, q, 1.0)
            e = np.r_[place - p, w]
            if abs(e).max() < 3e-4:
                return angles
            step = jac.T @ np.linalg.solve(jac @ jac.T + 1e-3 * np.eye(6), e)
            angles += step * min(1, 0.25 / abs(step).max())
        return None


def smooth(seconds):
    """From 0 to 1, slow at both ends"""
    t = np.linspace(0, 1, max(2, round(seconds / STEP) + 1))[1:]
    return t**3 * (10 - 15 * t + 6 * t**2)


def frame(z, x):
    """Orientation from the direction in which the gripper points and the one in which its fingers close"""
    z = np.array(z) / np.linalg.norm(z)
    x = np.array(x) - z * (z @ x)
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z], 1)
