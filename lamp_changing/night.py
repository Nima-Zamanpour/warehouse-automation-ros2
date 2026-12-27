"""Joins the garden and the arms. The arms have their own small model of what the robot knows: itself, the lamp and its pole,
all as seen from the robot. The real things happen in the garden."""

import mujoco
import numpy as np
from husky import BOX_AT, BOX_TOP, PADS, RACK, RACK_GLASS
from robot import STEP, Arm
from scene import build
from world import Eyes, World, kinds

OLD, NEW, LIT = [0.45, 0.42, 0.35, 0.9], [1, 1, 0.9, 0.7], [1.0, 0.9, 0.45, 1]


class Bulbs:
    """Only the bulb that the robot is working with is a real one with contacts. The others are only shown, and take turns
    with it when nothing moves."""

    def __init__(self, m, d, lamps):
        self.m, self.d = m, d
        self.geoms = np.flatnonzero(m.geom_bodyid == m.body("bulb").id)
        self.look = m.geom_rgba[self.geoms].copy()
        self.touch = m.geom_contype[self.geoms].copy(), m.geom_conaffinity[self.geoms].copy()
        self.old, self.missed = 0, 0
        for k in range(lamps):
            self.show(f"{k}_shown", OLD)
        for k in range(len(RACK)):
            self.show(f"new_{k}", NEW)
        self.hide()

    def show(self, name, color):
        for part in ("cap", "neck", "glass"):
            alpha = color[3] > 0
            self.m.geom(f"{name}_{part}").rgba = color if part == "glass" else [0.7, 0.7, 0.72, alpha]

    def hide(self):
        """no real bulb at the moment"""
        self.active = self.new = False
        self.m.geom_contype[self.geoms] = self.m.geom_conaffinity[self.geoms] = 0
        self.m.geom_rgba[self.geoms, 3] = 0
        self.rest()

    def rest(self):
        """must be called in every step, so that the unused bulb does not fall"""
        if not self.active:
            self.d.joint("bulb").qpos[:], self.d.joint("bulb").qvel[:] = [0, 0, -2, 1, 0, 0, 0], 0

    def real(self, new):
        self.active, self.new = True, new
        self.m.geom_contype[self.geoms], self.m.geom_conaffinity[self.geoms] = self.touch
        self.m.geom_rgba[self.geoms] = self.look
        self.d.joint("bulb").qvel[:] = 0


class Night(World):
    """A place where the robot has parked below lamp `k`"""

    def __init__(self, garden, d, bulbs, k, pose, wind, seed=0, lamp_empty=False):
        self.random, self.bulbs, self.k = np.random.default_rng(seed), bulbs, k
        self.true_m, self.true_d, self.prefix, self.wind = garden.model, d, f"{k}_", wind
        x, y, a = pose
        self.at, self.turn = (
            np.array([x, y, 0]),
            np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]),
        )
        self.hang = self.turn.T @ (garden.hooks[k] - self.at)
        self.m, self.names = build((0, 0), 0.0, self.hang, bulb=True, pole=garden.poles[k] - a, garden=False)
        self.d = mujoco.MjData(self.m)
        self._pair_up()
        self.sync()
        self.arms = {side: Arm(self.m, self.d, side, self.names, self.random) for side in ("left_", "right_")}
        self.left, self.right = self.arms.values()
        self.d.ctrl[self.motors[1]] = d.ctrl[self.motors[0]]
        self.eyes = Eyes(self, self.random)
        self.eyes.look()
        self.on_step, self.bumps, self.hardest = None, {}, 0.0
        for name, value in kinds(self.m).items():
            setattr(self, name, value)
        self.true = kinds(self.true_m, self.prefix)
        if not lamp_empty:
            bulbs.show(f"{k}_shown", [0, 0, 0, 0])
            self.bulb_in_lamp()
            bulbs.real(new=False)

    def _pair_up(self):
        """the same joints, motors and sensors in the garden and in the small model"""
        t, m = self.true_m, self.m
        joints = [m.joint(j).name for j in range(m.njnt) if m.joint(j).name.startswith(("left_", "right_"))]
        self.q = [np.array([x.joint(n).qposadr[0] for n in joints]) for x in (t, m)]
        self.v = [np.array([x.joint(n).dofadr[0] for n in joints]) for x in (t, m)]
        self.motors = [np.array([x.actuator(m.actuator(i).name).id for i in range(m.nu)]) for x in (t, m)]
        self.felt = [
            np.concatenate([np.arange(3) + x.sensor(m.sensor(i).name).adr[0] for i in range(m.nsensor)]) for x in (t, m)
        ]

    def sync(self):
        """what the robot measures: joint angles and the force sensors"""
        t, d = self.true_d, self.d
        d.qpos[self.q[1]], d.qvel[self.v[1]] = t.qpos[self.q[0]], t.qvel[self.v[0]]
        d.sensordata[self.felt[1]], d.time = t.sensordata[self.felt[0]], t.time
        mujoco.mj_kinematics(self.m, d)

    def true_lamp(self):
        neck, socket, axis = super().true_lamp()
        return self.turn.T @ (neck - self.at), self.turn.T @ (socket - self.at), self.turn.T @ axis

    def command(self):
        self.true_d.ctrl[self.motors[0]] = self.d.ctrl[self.motors[1]]

    def measure(self):
        self.sync()
        self._watch()
        self.eyes.look()

    def tick(self):
        """only for tests without ROS. Otherwise the garden does it"""
        self.command()
        self.wind.gust_for(STEP)
        self.bulbs.rest()
        mujoco.mj_step(self.true_m, self.true_d, round(STEP / self.true_m.opt.timestep))
        self.measure()
        if self.on_step:
            self.on_step(self)

    def look_at_lamp(self):
        """what a camera sees from below: "empty", "dark" (a bulb is in it) or "lit". Only a new bulb touches the contact and
        lights up"""
        s, b = self.true_d.body(self.prefix + "socket"), self.true_d.body("bulb")
        way = s.xmat.reshape(3, 3).T @ (b.xpos - s.xpos)
        if not self.bulbs.active or np.hypot(*way[:2]) > 0.01 or not 0.003 < way[2] < 0.03:
            return "empty"
        return "lit" if self.bulbs.new and 0.0220 < way[2] < 0.0232 else "dark"

    # Only for the simulation: a shown bulb becomes the real one and the other way round

    def dropped(self):
        """has the bulb fallen into the box?"""
        x, y, z = self.turn.T @ (self.true_d.body("bulb").xpos - self.at) - [*BOX_AT, 0]
        self.bulbs.hide()
        if max(abs(x), abs(y)) > 0.08 or z > BOX_TOP + 0.05:
            self.bulbs.missed += 1
            return
        self.bulbs.show(f"old_{min(self.bulbs.old, len(RACK) + 1)}", OLD)
        self.bulbs.old += 1

    def next_bulb(self, slot):
        self.bulbs.show(f"new_{slot}", [0, 0, 0, 0])
        x, y = RACK[slot]
        q, base = np.empty(4), np.empty(4)
        mujoco.mju_mat2Quat(base, self.turn.ravel())
        mujoco.mju_mulQuat(q, base, np.array([0, 1.0, 0, 0]))
        self.true_d.joint("bulb").qpos[:] = [*(self.at + self.turn @ [x, y, RACK_GLASS - 0.078]), *q]
        self.bulbs.real(new=True)

    def finish(self):
        """the bulb in the lamp is only shown from now on. Is it a new one and really in?"""
        now = self.look_at_lamp()
        if now != "empty":
            self.bulbs.show(f"{self.k}_shown", LIT if now == "lit" else OLD)
        self.true_m.light(f"{self.k}_glow").active = now == "lit"
        self.bulbs.hide()
        return now == "lit"


__all__ = ["PADS", "Bulbs", "Night"]
