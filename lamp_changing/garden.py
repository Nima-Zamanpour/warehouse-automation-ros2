"""A larger garden with several lamps. Every seed gives another one, and the robot knows none of them."""

import warnings
from dataclasses import dataclass, field

import mujoco
import numpy as np
from bulb import DEPTH, add_bulb, show_bulb
from husky import BOX_AT, PLATE, RACK, RACK_GLASS, STOWED, add_robot, tune
from scene import BOX, CYLINDER, LEAF, SOCKET, SPHERE, STONE, WOOD, G, add_lamp, add_pole, empty

SIZE = (20.0, 16.0)
START = (2.0, 8.0, 0.0)  # at the gate
HEDGE = [0.12, 0.28, 0.13, 1]
WAY = 1.5  # m, free between two things, so that the robot fits through


@dataclass
class Garden:
    model: mujoco.MjModel
    joints: list  # names of the joints of an arm
    hooks: list  # where the lamps hang
    poles: list  # directions from the hooks to the poles
    things: list = field(default_factory=list)  # (x, y, radius)


def _tree(w, r, x, y, size):
    w.add_geom(type=CYLINDER, pos=[x, y, 0.8], size=[0.1, 0.8, 0], rgba=WOOD)
    w.add_geom(type=SPHERE, pos=[x, y, 1.3 + size], size=[size, 0, 0], rgba=LEAF)


def _bench(w, r, x, y, size):
    a = r.uniform(0, np.pi)
    q = [np.cos(a / 2), 0, 0, np.sin(a / 2)]
    w.add_geom(type=BOX, pos=[x, y, 0.42], size=[0.7, 0.2, 0.03], quat=q, rgba=WOOD)
    w.add_geom(type=BOX, pos=[x, y, 0.2], size=[0.6, 0.14, 0.2], quat=q, rgba=STONE)


def _boxes(w, r, x, y, size):
    for z, s in ((0.3, 0.3), (0.75, 0.15)):
        w.add_geom(type=BOX, pos=[x, y, z], size=[s * 1.2, s, s], rgba=WOOD)


def _hedge(w, r, x, y, size):
    long = r.uniform(0.7, 1.4)
    half = [long, 0.3, 0.6] if r.random() < 0.5 else [0.3, long, 0.6]
    w.add_geom(type=BOX, pos=[x, y, 0.6], size=half, rgba=HEDGE)


def _birdhouse(w, r, x, y, size):
    """On its pole it is about as large and as high as a lamp"""
    w.add_geom(type=CYLINDER, pos=[x, y, 0.75], size=[0.04, 0.75, 0], rgba=WOOD)
    w.add_geom(type=BOX, pos=[x, y, 1.65], size=[0.14, 0.14, 0.16], rgba=WOOD)


KINDS = ((_tree, 0.7, 5), (_bench, 0.75, 2), (_boxes, 0.4, 2), (_hedge, 1.4, 3), (_birdhouse, 0.2, 1))


def _borders(w):
    x, y = SIZE
    w.add_geom(type=G.mjGEOM_PLANE, pos=[x / 2, y / 2, 0], size=[x, y, 0.1], rgba=[0.33, 0.40, 0.28, 1])
    w.add_geom(type=BOX, pos=[x / 2, 8, 0.01], size=[x / 2, 0.9, 0.012], rgba=[0.5, 0.48, 0.45, 1])
    w.add_geom(type=BOX, pos=[x / 2, -0.12, 1.0], size=[x / 2 + 0.24, 0.12, 1.0], rgba=STONE)
    w.add_geom(type=BOX, pos=[x + 0.12, y / 2, 1.0], size=[0.12, y / 2, 1.0], rgba=STONE)
    w.add_geom(type=BOX, pos=[-0.3, y / 2, 0.7], size=[0.3, y / 2, 0.7], rgba=HEDGE)
    for k in np.arange(0, x + 0.1, 1.25):
        w.add_geom(type=BOX, pos=[k, y, 0.5], size=[0.04, 0.04, 0.5], rgba=WOOD)
    for k in (0.35, 0.8):
        w.add_geom(type=BOX, pos=[x / 2, y, k], size=[x / 2, 0.02, 0.06], rgba=WOOD)
    w.add_geom(type=BOX, pos=[x - 2.5, y - 1.6, 1.3], size=[2.5, 1.6, 1.3], rgba=[0.55, 0.45, 0.38, 1])  # a shed


def build_garden(seed, lamps=4, night=True):
    r, s = np.random.default_rng(seed), empty(night)
    w, things = s.worldbody, [(*START[:2], 1.5), (SIZE[0] - 2.5, SIZE[1] - 1.6, 3.0)]
    _borders(w)

    def place(radius, edge, on_path=True):
        for _ in range(10000):
            p = r.uniform([edge, edge], np.array(SIZE) - edge)
            if not on_path and abs(p[1] - START[1]) < 0.9 + radius:
                continue
            if all(np.hypot(*(p - t[:2])) > radius + t[2] + WAY for t in things):
                things.append((*p, radius))
                return p
        return None

    hooks, poles = [], []
    for k in range(lamps):
        p = None
        while p is None or any(np.hypot(*(p - h[:2])) < 4 for h in hooks):
            if p is not None:
                things.pop()
            p = place(0.8, 2.2)
            assert p is not None, "no place for so many lamps"
        hook = np.array([*p, r.uniform(2.25, 2.5)])
        poles.append(r.uniform(-np.pi, np.pi))
        add_pole(w, hook, poles[-1], f"pole_{k}")
        add_lamp(s, hook, f"{k}_")
        show_bulb(s.body(f"{k}_socket"), f"{k}_shown", [0, 0, DEPTH])
        glow = dict(pos=[0, 0, -SOCKET - 0.12], dir=[0, 0, -1], cutoff=80, exponent=1, attenuation=[1, 0, 0.15])
        s.body(f"{k}_lamp").add_light(
            name=f"{k}_glow", active=False, diffuse=[1.0, 0.85, 0.55], castshadow=False, **glow
        )
        hooks.append(hook)
    for kind, radius, count in KINDS:
        for _ in range(count):
            size = radius * r.uniform(0.8, 1.0)
            if (p := place(size, size + 0.3, on_path=False)) is not None:
                kind(w, r, *p, size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # MuJoCo reports options of the attached models that it leaves out
        names = add_robot(s, START[:2], START[2])
        robot = s.body("robot")
        for k, (x, y) in enumerate(RACK):  # cap down
            show_bulb(robot, f"new_{k}", [x, y, RACK_GLASS - 0.078], [0, 1, 0, 0])
        for k in range(len(RACK) + 2):  # lying in the box
            x, y = BOX_AT[0] + (-0.028, 0.028)[k % 2], BOX_AT[1] + 0.04
            show_bulb(robot, f"old_{k}", [x, y, PLATE + 0.045 + 0.05 * (k // 2)], [np.sqrt(0.5), -np.sqrt(0.5), 0, 0])
        b = w.add_body(name="bulb", pos=[0, 0, -2], gravcomp=0)
        b.add_freejoint(name="bulb")
        add_bulb(b)
        m = s.compile()
    tune(m, names)
    return Garden(m, names, hooks, poles, things[2:])


def fold_arms(m, d, names):
    """both arms in their place for driving, and the motors hold them there"""
    for side, q in STOWED.items():
        for n, x in zip(names, q):
            d.joint(side + n).qpos[0] = x
            motor = m.actuator(side + n).id
            d.ctrl[motor] = -m.actuator_biasprm[motor, 1] * x
