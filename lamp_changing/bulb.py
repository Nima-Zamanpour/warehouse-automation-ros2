"""An E27 bulb and its socket. Both threads are helices made of small shapes. Only contact connects them."""

import mujoco
import numpy as np

GEOM = mujoco.mjtGeom
PITCH = 0.003629  # 7 turns per inch
RIDGE = 0.0009  # radius of the ridges of both threads
BULB_THREAD = 0.0131 - RIDGE  # outside 26.2 mm
SOCKET_THREAD = 0.01225 + RIDGE  # inside 24.5 mm
CORE = 0.0118  # radius of the bulb's metal between the ridges
DEPTH = 0.0225  # how deep the middle contact of the socket lies
GLASS = 0.030  # radius of the glass, a usual A60 bulb
GLASS_AT = -0.078  # its middle, seen from the tip
STIFF = dict(solref=[0.004, 1], solimp=[0.98, 0.999, 0.0002, 0.5, 2])
METAL, NO_CONTACT = [0.75, 0.76, 0.78, 1], dict(contype=0, conaffinity=0)


def helix(radius, turns, per_turn):
    a = np.arange(int(turns * per_turn) + 1) * 2 * np.pi / per_turn
    return np.stack([radius * np.cos(a), radius * np.sin(a), PITCH * a / 2 / np.pi], 1)


def add_socket(body, turns=3.0, friction=0.15, mass=0.0005):
    """The opening is at z = 0 and the socket goes towards +z."""
    kind = dict(friction=[friction, 0.001, 0.0001], mass=mass, **STIFF)
    points = helix(SOCKET_THREAD, turns, 32) + [0, 0, 0.002]
    for a, b in zip(points[:-1], points[1:]):
        body.add_geom(type=GEOM.mjGEOM_CAPSULE, fromto=[*a, *b], size=[RIDGE, 0, 0], rgba=[0.8, 0.65, 0.2, 1], **kind)
    floor = dict(pos=[0, 0, DEPTH + 0.006], size=[0.0145, 0.004, 0], rgba=[0.9, 0.9, 0.88, 1])
    body.add_geom(type=GEOM.mjGEOM_CYLINDER, **floor, **kind)
    middle = dict(pos=[0, 0, DEPTH + 0.008], size=[0.005, 0.008, 0], rgba=[0.9, 0.5, 0.2, 1])
    body.add_geom(type=GEOM.mjGEOM_CYLINDER, **middle, **kind)


def add_bulb(body, turns=3.0, friction=0.15, mass=0.05, glass=(1, 1, 0.9, 0.6), touch=True):
    """The tip is at z = 0 and points to +z, the glass is below."""
    kind = dict(friction=[friction, 0.001, 0.0001], mass=0, **STIFF) if touch else dict(mass=0, **NO_CONTACT)
    for p in helix(BULB_THREAD, turns, 24) - [0, 0, 0.0055 + PITCH * turns]:
        body.add_geom(type=GEOM.mjGEOM_SPHERE, pos=p, size=[RIDGE, 0, 0], rgba=METAL, **kind)
    tip = dict(pos=[0, 0, -0.002], size=[0.0045, 0.002, 0], rgba=[0.4, 0.4, 0.4, 1])
    body.add_geom(type=GEOM.mjGEOM_CYLINDER, **tip, **kind)
    end = dict(pos=[0, 0, -0.0055], size=[CORE, CORE, 0.0045], rgba=[0.2, 0.2, 0.2, 1])  # the black, tapered end
    body.add_geom(type=GEOM.mjGEOM_ELLIPSOID, **end, **kind)
    core = dict(pos=[0, 0, -0.01525], size=[CORE, 0.00975, 0], rgba=METAL)
    body.add_geom(type=GEOM.mjGEOM_CYLINDER, **core, **{**kind, "mass": 0.3 * mass})
    for z, r in ((-0.030, 0.0135), (-0.040, 0.017), (-0.050, 0.0205)):
        body.add_geom(type=GEOM.mjGEOM_CYLINDER, pos=[0, 0, z], size=[r, 0.005, 0], mass=0, rgba=glass, **NO_CONTACT)
    ball = dict(pos=[0, 0, GLASS_AT], size=[GLASS, 0, 0], rgba=glass, mass=0.7 * mass, **STIFF)
    body.add_geom(name=f"{body.name}_glass", type=GEOM.mjGEOM_SPHERE, **ball, **({} if touch else NO_CONTACT))


def show_bulb(body, name, pos, quat=(1, 0, 0, 0)):
    """a bulb that is only visible, without contact and mass. Hidden until its color gets an alpha"""
    b = body.add_body(name=name, pos=pos, quat=quat)
    kind = dict(mass=0, rgba=[1, 1, 1, 0], **NO_CONTACT)
    b.add_geom(name=name + "_cap", type=GEOM.mjGEOM_CYLINDER, pos=[0, 0, -0.014], size=[0.0128, 0.012, 0], **kind)
    b.add_geom(name=name + "_neck", type=GEOM.mjGEOM_CYLINDER, pos=[0, 0, -0.039], size=[0.017, 0.014, 0], **kind)
    b.add_geom(name=name + "_glass", type=GEOM.mjGEOM_SPHERE, pos=[0, 0, GLASS_AT], size=[GLASS, 0, 0], **kind)
