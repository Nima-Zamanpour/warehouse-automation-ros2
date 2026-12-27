"""Can a Robotiq 2F-85 turn a bulb? The wrist below is a simple stand-in for the arm: it pushes with a limited force."""

import sys
from multiprocessing import Pool
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from bulb import GLASS_AT, add_bulb, add_socket  # noqa: E402

PADS = 0.145 + 0.0108  # from the flange to the middle of the finger pads


def model(friction=0.15, soft=0.004):
    """soft: rubber pads flatten on the glass and so resist twisting, about 2/3 * friction * radius of the flat spot"""
    s = mujoco.MjSpec()
    o = s.option
    o.timestep, o.integrator = 0.001, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    o.impratio = 1000  # firm friction. With 10, a held bulb slowly tips over, about 3 degrees per second
    o.cone, s.memory = mujoco.mjtCone.mjCONE_ELLIPTIC, 2**27
    add_socket(s.worldbody.add_body(name="socket", pos=[0, 0, 0.5]), friction=friction)
    w = s.worldbody.add_body(name="wrist", pos=[0, 0, 0.49 + GLASS_AT - PADS], gravcomp=1)
    for n, a in (("x", [1, 0, 0]), ("y", [0, 1, 0]), ("z", [0, 0, 1])):
        w.add_joint(name=n, type=mujoco.mjtJoint.mjJNT_SLIDE, axis=a, damping=60, armature=2)
    w.add_joint(name="turn", axis=[0, 0, 1], armature=0.05, damping=0.02)
    w.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.03, 0.005, 0], mass=0.2, contype=0, conaffinity=0)
    g = mujoco.MjSpec.from_file(str(HERE / "models/robotiq_2f85/2f85.xml"))
    g.option.impratio = 1000  # as in the whole scene
    for x in g.bodies[1:]:
        x.gravcomp = 1
    for x in g.geoms:
        if "pad" in x.name and soft:
            x.condim, x.friction = 4, [0.7, soft, 0.0001]
    s.attach(g, prefix="g_", frame=w.add_frame())
    b = s.worldbody.add_body(name="bulb", pos=[0, 0, 0.49])
    b.add_freejoint(name="bulb")
    add_bulb(b, friction=friction)
    return s.compile()


class Rig:
    """The wrist turns at most 180 degrees per second and from -1 to 1 turns, as the last joint of a UR5e."""

    def __init__(self, beside=(0, 0), start=0.0, friction=0.15, soft=0.002, grip=255, give=1000):
        self.m = model(friction, soft)
        self.d = mujoco.MjData(self.m)
        self.beside, self.grip, self.give = np.array(beside), grip, give
        self.goal, self.close = 0.0, grip
        self.d.qpos[:2] = beside
        bulb = self.d.joint("bulb")
        bulb.qpos[:2] = beside
        bulb.qpos[3:] = [np.cos(start / 2), 0, 0, np.sin(start / 2)]
        at = bulb.qpos.copy()
        for _ in range(600):  # the bulb is held in the air until the fingers have it
            self.step(height=0.0)
            bulb.qpos[:], bulb.qvel[:] = at, 0
        self.run(0.4, height=0.0)
        glass, palm = self.m.geom("bulb_glass").id, self.m.body("g_base").id
        near = [g for g in range(self.m.ngeom) if self.m.geom_bodyid[g] == palm and self.m.geom_contype[g]]
        self.gap = min(mujoco.mj_geomDistance(self.m, self.d, glass, g, 0.1, None) for g in near)

    z = property(lambda s: s.d.qpos[2])
    turn = property(lambda s: s.d.qpos[3] / 2 / np.pi)
    depth = property(lambda s: 1000 * (s.d.joint("bulb").qpos[2] - 0.5))

    def step(self, push=0.0, height=None, speed=0.0, torque=3.0):
        m, d = self.m, self.d
        q, v, f = d.qpos[:4], d.qvel[:4], d.qfrc_applied[:4]
        f[:2] = self.give * (self.beside - q[:2])
        f[2] = push if height is None else np.clip(4000 * (height - q[2]), -40, 40)
        if speed:
            self.goal = np.clip(self.goal + speed * 2 * np.pi * m.opt.timestep, q[3] - 0.3, q[3] + 0.3)
        f[3] = np.clip(60 * (self.goal - q[3]) - 1.5 * (v[3] - speed * 2 * np.pi), -torque, torque)
        d.ctrl[0] = self.close
        mujoco.mj_step(m, d)

    def run(self, seconds, **kind):
        for _ in range(round(seconds / self.m.opt.timestep)):
            self.step(**kind)

    def turn_to(self, goal, stop=None, **kind):
        """turns the wrist to `goal` turns. Ends early if it gets stuck or `stop` says so"""
        way, stuck, self.goal = np.sign(goal - self.turn), 0, self.d.qpos[3]
        while (goal - self.turn) * way > 0.01:
            self.step(speed=0.5 * way, **kind)
            stuck = stuck + 1 if self.d.qvel[3] * way < 0.3 else 0
            if stuck > 300:
                return "stuck"
            if stop and stop():
                return "stopped"

    def grip_again(self, goal):
        z = self.z
        self.close = 0
        self.run(0.5, height=z)
        self.turn_to(goal, height=z)
        self.find_middle()
        self.close = self.grip
        z = self.z
        self.run(0.5, height=z)

    def find_middle(self):
        """touches the bulb gently with the palm and goes back by a known distance, so the fingers grip its middle"""
        still = 0
        for _ in range(3000):
            self.step(push=4)
            still = still + 1 if abs(self.d.qvel[2]) < 0.002 else 0
            if still > 100:
                break
        self.run(0.6, height=self.z - self.gap)

    def comes_off(self, force):
        """a short pull: does the bulb come along?"""
        z = self.z
        for _ in range(300):
            self.step(push=-force)
            if z - self.z > 0.004:
                return True
        return False

    def screw_in(self, torque=1.0):
        """first backwards until it clicks, then in until the wrist gets stuck"""
        self.run(0.6, push=5)
        heights = []

        def click():
            heights.append(self.z)  # the bulb jumps up into the socket when the start of the thread passes
            return len(heights) > 60 and heights[-1] - heights[-60] > 0.0012

        self.turn_to(-1, click, push=5, torque=torque)
        for grips in range(1, 5):
            if self.turn_to(1, push=5, torque=torque) == "stuck":
                return grips
            if self.comes_off(10):
                return 0
            self.grip_again(-1)
        return 0

    def screw_out(self):
        self.grip_again(1)  # comes from below
        for grips in range(1, 5):
            self.turn_to(-1, push=-3)
            if self.comes_off(15):
                self.run(1, height=self.z - 0.05)
                glass = self.d.geom("bulb_glass").xpos - self.d.body("wrist").xpos - [0, 0, PADS]
                return grips if np.linalg.norm(glass) < 0.012 else 0
            self.grip_again(1)
        return 0


def job(a):
    r = Rig((a[0] / 1000, 0), *a[1:])
    grips = r.screw_in()
    inside, z = r.depth, r.z
    if not grips:
        return a, 0, inside, 0, 0, 0
    r.close = 0
    r.run(0.5, height=z)
    r.run(0.6, height=z - 0.08)
    hangs = r.depth
    return a, grips, inside, hangs, r.screw_out(), r.depth


if __name__ == "__main__":
    kinds = [
        (0, 0.15, 0.002, 255),
        (2, 0.15, 0.002, 255),
        (3, 0.15, 0.002, 255),
        (2, 0.3, 0.002, 255),
        (2, 0.15, 0.001, 255),
    ]
    jobs = [(mm, s, f, x, g) for mm, f, x, g in kinds for s in np.arange(6) * np.pi / 3 + 0.2]
    if len(sys.argv) > 1:  # one half of the jobs, to run both halves in turn
        jobs = jobs[int(sys.argv[1]) :: 2]
    with Pool(12) as p:
        for a, grips, inside, hangs, out, depth in p.imap(job, jobs, chunksize=1):
            text = "%d mm beside, start %.1f, friction %.2f, soft %.3f, grip %d" % a
            print(
                text,
                "| in with %d grips, %.1f mm, let go %.1f | out with %d grips, %.0f mm"
                % (grips, inside, hangs, out, depth),
            )
