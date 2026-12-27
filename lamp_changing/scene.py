"""A garden at night with a lamp that swings on a cable in the wind, and the robot."""

import warnings

import mujoco
import numpy as np
from bulb import GLASS_AT, STIFF, add_bulb, add_socket
from husky import PADS, add_robot, tune

G = mujoco.mjtGeom
BOX, CYLINDER, SPHERE, CAPSULE = G.mjGEOM_BOX, G.mjGEOM_CYLINDER, G.mjGEOM_SPHERE, G.mjGEOM_CAPSULE
CABLE = 0.85
NECK = CABLE + 0.01  # below the hook: here the left arm holds the lamp
SOCKET = CABLE + 0.095  # below the hook: the opening of the socket
HANG = np.array([2.6, 3.4, 2.35])  # the hook, if nothing else is given
SHOW = dict(contype=0, conaffinity=0)
WOOD, STONE, DARK, LEAF = [0.45, 0.32, 0.2, 1], [0.5, 0.5, 0.52, 1], [0.1, 0.11, 0.13, 1], [0.15, 0.35, 0.16, 1]


def _ring(spec, name, profile, count=48):
    a = np.arange(count) * 2 * np.pi / count
    points = [np.stack([r * np.cos(a), r * np.sin(a), np.full(count, z)], 1) for r, z in profile]
    faces, k = [], len(profile)
    for i in range(k):
        for j in range(count):
            p, q = i * count + j, i * count + (j + 1) % count
            r, s = (i + 1) % k * count + j, (i + 1) % k * count + (j + 1) % count
            faces += [[p, q, r], [q, s, r]]
    spec.add_mesh(name=name, uservert=np.concatenate(points).ravel(), userface=np.ravel(faces))


def _light(s, night):
    v = s.visual
    s.stat.extent, v.map.znear, v.quality.shadowsize = 3, 0.01, 4096
    v.global_.offwidth, v.global_.offheight = 1280, 960
    v.headlight.ambient, v.headlight.diffuse = ([0.13, 0.15, 0.21], [0] * 3) if night else ([0.45] * 3, [0.1] * 3)
    v.headlight.specular = [0] * 3
    up, down = ([0.015, 0.02, 0.05], [0.03, 0.04, 0.08]) if night else ([0.6, 0.75, 0.9], [0.9, 0.93, 0.96])
    sky = dict(type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT)
    s.add_texture(name="sky", rgb1=up, rgb2=down, width=128, height=768, **sky)
    moon = dict(pos=[-3, -2, 8], dir=[0.4, 0.35, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    s.worldbody.add_light(name="moon", diffuse=[0.16, 0.19, 0.28] if night else [0.7] * 3, specular=[0.05] * 3, **moon)


def add_pole(w, hang, angle=0.0, name="pole"):
    """`angle` is the direction from the hook to the pole"""
    x, y, z = hang
    c, s = np.cos(angle), np.sin(angle)
    foot = [x + 0.75 * c, y + 0.75 * s]
    w.add_geom(name=name, type=CYLINDER, pos=[*foot, z / 2 + 0.1], size=[0.045, z / 2 + 0.1, 0], rgba=DARK)
    beam = [*foot, z + 0.15, x - 0.05 * c, y - 0.05 * s, z + 0.15]
    w.add_geom(type=CAPSULE, fromto=beam, size=[0.02, 0, 0], rgba=DARK)
    w.add_geom(type=CAPSULE, fromto=[x, y, z + 0.15, x, y, z], size=[0.008, 0, 0], rgba=DARK)


def _garden(w, hang, pole=0.0):
    w.add_geom(type=G.mjGEOM_PLANE, size=[12, 12, 0.1], rgba=[0.33, 0.40, 0.28, 1])
    w.add_geom(type=BOX, pos=[1, 3.4, 0.01], size=[3.4, 1.0, 0.012], rgba=[0.5, 0.48, 0.45, 1])
    add_pole(w, hang, pole)
    for k in np.arange(-3, 6.1, 1.0):
        w.add_geom(type=BOX, pos=[k, 5.6, 0.5], size=[0.04, 0.04, 0.5], rgba=WOOD)
    for k in (0.35, 0.8):
        w.add_geom(type=BOX, pos=[1.5, 5.6, k], size=[4.5, 0.02, 0.06], rgba=WOOD)
    w.add_geom(type=BOX, pos=[-2.6, 3.2, 1.2], size=[0.12, 2.0, 1.2], rgba=STONE)
    for p, size in (([-0.4, 4.6, 0.3], 0.3), ([0.35, 4.7, 0.2], 0.2), ([-0.35, 4.6, 0.75], 0.15)):
        w.add_geom(type=BOX, pos=p, size=[size * 1.2, size, size], rgba=WOOD)
    for a, b, r in ((4.6, 1.2, 0.75), (-1.4, 0.6, 0.6)):
        w.add_geom(type=CYLINDER, pos=[a, b, 0.8], size=[0.09, 0.8, 0], rgba=WOOD)
        w.add_geom(type=SPHERE, pos=[a, b, 1.9], size=[r, 0, 0], rgba=LEAF)
    w.add_geom(type=BOX, pos=[0.9, 1.6, 0.42], size=[0.6, 0.18, 0.03], rgba=WOOD)
    w.add_geom(type=BOX, pos=[0.9, 1.6, 0.2], size=[0.5, 0.12, 0.2], rgba=STONE)


def add_lamp(s, hang, name=""):
    """`name` goes in front of all its names, if there are several lamps"""
    b = s.worldbody.add_body(name=name + "lamp", pos=hang)
    b.add_joint(name=name + "swing", type=mujoco.mjtJoint.mjJNT_BALL, damping=0.02)
    b.add_geom(
        name=name + "cable",
        type=CAPSULE,
        fromto=[0, 0, 0, 0, 0, -CABLE],
        size=[0.004, 0, 0],
        rgba=DARK,
        mass=0.05,
        **SHOW,
    )
    neck = dict(pos=[0, 0, -CABLE - 0.02], size=[0.028, 0.045, 0], rgba=[0.75, 0.76, 0.78, 1])
    b.add_geom(name=name + "neck", type=CYLINDER, mass=0.25, **neck, **STIFF)
    profile = [(0.03, 0), (0.06, -0.02), (0.17, -0.13), (0.165, -0.13), (0.055, -0.025), (0.026, -0.005)]
    if "shade" not in [x.name for x in s.meshes]:
        _ring(s, "shade", profile)
    b.add_geom(
        type=G.mjGEOM_MESH, meshname="shade", pos=[0, 0, -CABLE - 0.06], rgba=[0.12, 0.42, 0.36, 1], mass=0, **SHOW
    )
    for i, a in enumerate(np.arange(24) * np.pi / 12):  # the same shade for distances, as the mesh would count as solid
        ends = [f(a) * r for r in (0.06, 0.17) for f in (np.cos, np.sin)]
        line = [ends[0], ends[1], -CABLE - 0.08, ends[2], ends[3], -CABLE - 0.19]
        b.add_geom(name=f"{name}shade_{i}", type=CAPSULE, fromto=line, size=[0.004, 0, 0], group=4, mass=0)
    sail = dict(pos=[0, 0, -CABLE - 0.12], size=[0.15, 0.15, 0.075], rgba=[0, 0, 0, 0], fluid_ellipsoid=1, group=4)
    b.add_geom(name=name + "sail", type=G.mjGEOM_ELLIPSOID, mass=0.35, **sail, **SHOW)
    socket = b.add_body(name=name + "socket", pos=[0, 0, -SOCKET])
    add_socket(socket)
    socket.add_geom(
        type=CYLINDER, pos=[0, 0, 0.014], size=[0.021, 0.013, 0], rgba=[0.2, 0.2, 0.2, 1], mass=0.03, **SHOW
    )


def empty(night=True):
    """only the light and the settings of the physics"""
    s = mujoco.MjSpec()
    o = s.option
    o.timestep, o.integrator = 0.001, mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    o.impratio = 1000  # firm friction. With 10, a held bulb slowly tips over, about 3 degrees per second
    o.cone, s.memory = mujoco.mjtCone.mjCONE_ELLIPTIC, 2**28
    _light(s, night)
    return s


def build(at, yaw, hang=HANG, night=True, held=False, bulb=False, pole=0.0, garden=True):
    """`held` only shows a bulb in the right gripper, `bulb` adds a real one that can move. `pole` is the
    direction from the lamp to its pole, 0 is behind the lamp as seen from the robot. Without `garden`, there is nothing
    else around.

    Returns the model and the names of the joints of an arm."""
    s = empty(night)
    if garden:
        _garden(s.worldbody, hang, pole)
    else:
        add_pole(s.worldbody, hang, pole)
    add_lamp(s, hang)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # MuJoCo reports options of the attached models that it leaves out
        names = add_robot(s, at, yaw)
        if held:
            add_bulb(s.body("right_tool0").add_body(name="new_bulb", pos=[0, 0, PADS - GLASS_AT]), touch=False)
        if bulb:
            b = s.worldbody.add_body(name="bulb", pos=[0, 0, -2])
            b.add_freejoint(name="bulb")
            add_bulb(b)
        m = s.compile()
    tune(m, names)
    return m, names


class Wind:
    """Gusts around a steady wind. The lamps swing and everything that belongs to the robot stands still."""

    def __init__(self, m, mean=(3.5, 2.0, 0), gust=1.5, seed=0):
        self.m, self.mean, self.gust = m, np.array(mean), gust
        self.random, self.now = np.random.default_rng(seed), np.zeros(3)
        m.opt.density, m.opt.viscosity = 1.2, 1.8e-5
        swings = [m.joint(k) for k in range(m.njnt) if m.joint(k).name.endswith("swing")]
        self.q = np.concatenate([np.arange(4) + j.qposadr[0] for j in swings])
        self.v = np.concatenate([np.arange(3) + j.dofadr[0] for j in swings])

    def gust_for(self, seconds):
        """changes the wind a little. A gust lasts about 1.5 s"""
        kick = self.random.normal(0, 1, 3) * [1, 1, 0.15] * self.gust * np.sqrt(2 * seconds / 1.5)
        self.now += -seconds * self.now / 1.5 + kick
        self.m.opt.wind[:] = self.mean + self.now

    def blow(self, d, seconds, each=None):
        """calls `each` ten times per second"""
        m, n = self.m, round(0.01 / self.m.opt.timestep)
        still = np.setdiff1d(np.arange(m.nq), self.q)
        rest = d.qpos[still].copy()
        for i in range(round(seconds / 0.01)):
            self.gust_for(0.01)
            for _ in range(n):
                mujoco.mj_step(m, d)
                d.qpos[still], d.qvel[np.setdiff1d(np.arange(m.nv), self.v)] = rest, 0
            if each and i % 10 == 0:
                each()
