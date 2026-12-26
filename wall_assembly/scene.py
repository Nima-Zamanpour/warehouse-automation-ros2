"""The scene: a wall with horizontal holes, threaded rods and nuts, and one or two mobile robots.

x goes along the wall, y into the wall (its surface is at y = 0), z up.
"""

import os

os.environ.setdefault("MUJOCO_GL", "egl")  # draws without a window

import mujoco
import numpy as np
from isaacimi.mujoco_sim.urdf_import import tune_motors

HOLES = 6
SPACING, HOLE_HEIGHT = 0.45, 0.95  # m
ROD_RADIUS, ROD_LENGTH = 0.012, 0.11  # m
CLEARANCE = 0.001  # m, between a rod and its hole on each side
HOLE_DEPTH = 0.050  # m
PARKING = np.array([0.0, -0.80])  # where the middle of the robot should be, seen from a hole
NUT_FLAT, NUT_HALF = 0.018, 0.009  # m, from the middle of a nut to its flat sides and to its front
TRAY = np.array([-0.24, -0.06, 0.43])  # on the robot
INSERTER, FIXER = "inserter_", "fixer_"  # the names of all parts of a robot start with its name
ROBOT_GROUP, ROD_GROUP = 1, 2  # of the shapes that move, so that a picture can leave them out

GEOM = mujoco.mjtGeom
BOX, CYLINDER = GEOM.mjGEOM_BOX, GEOM.mjGEOM_CYLINDER
INTO_WALL = [0.7071068, -0.7071068, 0, 0]  # turns z into y
DARK, GOLD, THREAD = [0.10, 0.11, 0.13, 1], [0.95, 0.75, 0.10, 1], [0.78, 0.58, 0.05, 1]
ONLY_RODS = {"contype": 2, "conaffinity": 2}
ONLY_NUTS = {"contype": 4, "conaffinity": 4}  # the outside of a nut touches the fingers and the wall
# MuJoCo holds light parts softly. Without this, the thread would pull the nut into the wall, or the rod out of it.
STIFF = {"solref": [0.004, 1], "solimp": [0.99, 0.999, 0.001, 0.5, 2]}
NO_CONTACT = {"contype": 0, "conaffinity": 0}
# A nut lies in the tray so that two of its corners fit into the fingers, which are turned by 45 degrees
NUT_TURN = np.radians(45 + 30)
NUT_IN_TRAY = [0, np.cos(NUT_TURN / 2), -np.sin(NUT_TURN / 2), 0]


def hole_position(number: int) -> np.ndarray:
    return np.array([SPACING * number, 0.0, HOLE_HEIGHT])


def build(robots: tuple[str, ...], parts: int) -> tuple[mujoco.MjModel, list[str]]:
    """The model, and the names of the joints of an arm. Parts: how many rods there are, and how many nuts."""
    from robot_model import add_robot  # it needs the sizes from this file

    spec = mujoco.MjSpec()
    spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    spec.option.cone, spec.option.impratio = mujoco.mjtCone.mjCONE_ELLIPTIC, 10
    spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_MIDPHASE  # it would not notice that a stop has moved
    spec.memory = 2**28  # bytes. A part that has fallen down has many contacts, and the default is too small for them.
    spec.option.noslip_iterations = 5  # or a held rod slowly creeps out of the fingers
    _add_looks(spec)
    _add_wall(spec)
    for robot in robots:
        joints = add_robot(spec, robot)
    for i in range(parts):
        _add_rod(spec, i, in_tray=INSERTER in robots)
        if FIXER in robots:
            _add_nut(spec, i)
    model = spec.compile()
    for robot in robots:
        tune_motors(model, f"{robot}arm_", joints)
    model.geom_group[(model.geom_bodyid != 0) & (model.geom_group < 3)] = ROBOT_GROUP
    for i in range(parts):
        model.geom_group[model.geom_bodyid == model.body(f"rod_{i}").id] = ROD_GROUP
    return model, joints


def _add_looks(spec) -> None:
    spec.stat.extent, spec.visual.quality.shadowsize, spec.visual.map.znear = 1.0, 2048, 0.01
    # No reflections, and little light from the camera itself: both would jump at the edges between parts of the wall
    spec.visual.headlight.ambient, spec.visual.headlight.diffuse = [0.55] * 3, [0.08] * 3
    spec.visual.headlight.specular = [0.0] * 3
    spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 960
    spec.add_texture(
        name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.88, 0.91, 0.94], rgb2=[0.66, 0.70, 0.74], width=128, height=768,
    )  # fmt: skip
    # The lamp is far away, so its light comes from the same direction at every hole
    middle = np.array([SPACING * (HOLES - 1) / 2, -0.4, 0.6])
    lamp = middle + [-5.0, -8.0, 8.0]
    spec.worldbody.add_light(
        pos=lamp, dir=middle - lamp, type=mujoco.mjtLightType.mjLIGHT_SPOT, cutoff=24, exponent=0,
        attenuation=[1, 0, 0], diffuse=[0.65] * 3, specular=[0.1] * 3,
    )  # fmt: skip
    spec.worldbody.add_geom(
        type=GEOM.mjGEOM_PLANE, size=[9, 9, 0.1], rgba=[0.66, 0.67, 0.69, 1], contype=3, conaffinity=3
    )


def _add_wall(spec) -> None:
    """MuJoCo has no holes. Around each hole, a ring of 16 small boxes carries the contacts, and a mesh is only for the
    looks. Simple boxes make the rest of the wall."""
    world = spec.worldbody
    look = {"type": BOX, "rgba": [0.80, 0.79, 0.76, 1], "contype": 3, "conaffinity": 3}
    first, last = -1.4, SPACING * (HOLES - 1) + 1.4
    half, thick, height = 0.06, 0.12, 1.7  # of the square around a hole, of the wall
    middle, long = (first + last) / 2, (last - first) / 2
    low, high = HOLE_HEIGHT - half, HOLE_HEIGHT + half
    world.add_geom(pos=[middle, thick, low / 2], size=[long, thick, low / 2], **look)
    world.add_geom(pos=[middle, thick, (high + height) / 2], size=[long, thick, (height - high) / 2], **look)
    edges = [first] + [SPACING * i + side * half for i in range(HOLES) for side in (-1, 1)] + [last]
    for left, right in zip(edges[::2], edges[1::2]):
        world.add_geom(pos=[(left + right) / 2, thick, HOLE_HEIGHT], size=[(right - left) / 2, thick, half], **look)

    hole, ring, deep = ROD_RADIUS + CLEARANCE, 0.02, HOLE_DEPTH / 2
    _add_plate(spec, hole, half)
    contact = {"type": BOX, "friction": [0.25, 0.005, 0.0001], "rgba": [0, 0, 0, 0], "contype": 6, "conaffinity": 6}
    for i in range(HOLES):
        x = SPACING * i
        for angle in np.arange(16) * np.pi / 8:
            # in the plane of the wall: x and z
            world.add_geom(
                pos=[x + (hole + ring / 2) * np.cos(angle), deep, HOLE_HEIGHT + (hole + ring / 2) * np.sin(angle)],
                quat=[np.cos(angle / 2), 0, -np.sin(angle / 2), 0],
                size=[ring / 2, deep, (hole + ring) * np.tan(np.pi / 16)], **contact,
            )  # fmt: skip
        inner = 0.022  # half of a square that lies inside the ring and around the hole
        wide = (half - inner) / 2
        for s in (-1, 1):
            world.add_geom(pos=[x + s * (inner + wide), deep, HOLE_HEIGHT], size=[wide, deep, half], **contact)
            world.add_geom(pos=[x, deep, HOLE_HEIGHT + s * (inner + wide)], size=[inner, deep, wide], **contact)
        world.add_geom(
            type=BOX, pos=[x, HOLE_DEPTH + 0.01, HOLE_HEIGHT], size=[half, 0.01, half], rgba=DARK, **ONLY_RODS
        )
        world.add_geom(
            type=GEOM.mjGEOM_MESH, meshname="plate", pos=[x, 0, HOLE_HEIGHT], rgba=look["rgba"], **NO_CONTACT
        )


def _add_plate(spec, hole: float, half: float) -> None:
    """A square with a round hole, as a mesh"""
    count = 64
    around = np.arange(count) * 2 * np.pi / count
    circle = np.stack([np.cos(around), np.sin(around)], axis=1)
    square = circle / np.abs(circle).max(axis=1, keepdims=True)
    rings = [(circle * hole, 0), (square * half, 0), (square * half, HOLE_DEPTH), (circle * hole, HOLE_DEPTH)]
    points = np.concatenate([np.column_stack([xz[:, 0], np.full(count, y), xz[:, 1]]) for xz, y in rings])
    spec.add_mesh(name="plate", uservert=points.ravel(), userface=np.ravel(_faces(count)))


def _faces(count: int) -> list:
    """Triangles between four rings of points, and back to the first one"""
    faces = []
    for k in range(4):
        for i in range(count):
            a, b = count * k + i, count * k + (i + 1) % count
            c, d = count * ((k + 1) % 4) + i, count * ((k + 1) % 4) + (i + 1) % count
            faces += [[a, c, b], [b, c, d]]
    return faces


def rod_in_tray(number: int) -> np.ndarray:
    """Where the middle of a rod is, seen from the robot. The rods stand on their tips."""
    column, row = number % 2, number // 2
    return TRAY + [-0.04 + 0.08 * column, -0.08 + 0.08 * row, 0.024 + ROD_LENGTH / 2]


def _add_rod(spec, number: int, in_tray: bool) -> None:
    body = spec.worldbody.add_body(name=f"rod_{number}", pos=[*(PARKING + rod_in_tray(number)[:2]), 0.5])
    body.add_freejoint()
    body.add_geom(
        type=CYLINDER, size=[ROD_RADIUS, ROD_LENGTH / 2, 0], rgba=GOLD, density=2700, friction=[0.25, 0.005, 0.0001],
        priority=1, solref=[0.006, 1], **ONLY_RODS,
    )  # fmt: skip
    for z in np.arange(-ROD_LENGTH / 2 + 0.004, ROD_LENGTH / 2, 0.006):  # the thread is only for the looks
        size = [ROD_RADIUS + 0.0003, 0.0011, 0]
        body.add_geom(type=CYLINDER, size=size, pos=[0, 0, z], rgba=THREAD, mass=0, **NO_CONTACT)
    if in_tray:
        _hold(spec, f"tray_rod_{number}", f"{INSERTER}platform", body.name, rod_in_tray(number), [0, 1, 0, 0])
    _hold(spec, f"fix_rod_{number}", "world", body.name, [0, 0, 0], [1, 0, 0, 0], active=False)


def nut_in_tray(number: int) -> np.ndarray:
    """Where the middle of a nut is, seen from the robot. The nuts lie on pins."""
    return rod_in_tray(number) - [0, 0, ROD_LENGTH / 2 - 0.012 - NUT_HALF]


def _add_nut(spec, number: int) -> None:
    """MuJoCo treats a mesh as if it had no holes, so a ring of 12 small boxes touches the rod, and the mesh only touches
    the fingers and the wall. What the thread does is calculated in world.py."""
    if number == 0:
        _add_nut_mesh(spec)
    body = spec.worldbody.add_body(name=f"nut_{number}", pos=[*(PARKING + nut_in_tray(number)[:2]), 0.5])
    body.add_freejoint()
    body.add_geom(
        type=GEOM.mjGEOM_MESH, meshname="nut", rgba=[0, 0, 0, 0], mass=0.1, priority=1, friction=[0.25, 0.005, 0.0001],
        **STIFF, **ONLY_NUTS,
    )  # fmt: skip
    body.add_geom(type=GEOM.mjGEOM_MESH, meshname="nut_look", rgba=[0.93, 0.36, 0.12, 1], mass=0, **NO_CONTACT)
    hole, ring = ROD_RADIUS + CLEARANCE, 0.004
    for angle in np.arange(12) * np.pi / 6:
        body.add_geom(
            type=BOX, pos=[(hole + ring / 2) * np.cos(angle), (hole + ring / 2) * np.sin(angle), 0],
            quat=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)], rgba=[0, 0, 0, 0], mass=0,
            size=[ring / 2, (hole + ring) * np.tan(np.pi / 12), NUT_HALF], **ONLY_RODS,
        )  # fmt: skip
    # Inside the nut, a stop for the end of the rod. It moves back when the nut turns. It must not start exactly in the
    # middle of the nut, because MuJoCo would then ignore its position.
    body.add_geom(
        name=f"nut_{number}_stop", type=CYLINDER, size=[ROD_RADIUS, 0.002, 0], pos=[0, 0, 0.003], rgba=[0, 0, 0, 0], mass=0, condim=1,
        priority=2, solref=[0.004, 1], **ONLY_RODS,
    )  # fmt: skip
    _hold(spec, f"tray_nut_{number}", f"{FIXER}platform", body.name, nut_in_tray(number), NUT_IN_TRAY)
    _hold(spec, f"fix_nut_{number}", "world", body.name, [0, 0, 0], [1, 0, 0, 0], active=False)


def _add_nut_mesh(spec) -> None:
    count = 60
    around = np.arange(count) * 2 * np.pi / count
    circle = np.stack([np.cos(around), np.sin(around)], axis=1)
    to_flat = (around + np.pi / 6) % (np.pi / 3) - np.pi / 6  # flat sides at 0, 60, 120, ... degrees
    outside = circle * (NUT_FLAT / np.cos(to_flat))[:, None]
    inside = circle * (ROD_RADIUS + CLEARANCE)
    rings = [(inside, NUT_HALF), (outside, NUT_HALF), (outside, -NUT_HALF), (inside, -NUT_HALF)]
    points = np.concatenate([np.column_stack([xy, np.full(count, z)]) for xy, z in rings])
    spec.add_mesh(name="nut_look", uservert=points.ravel(), userface=np.ravel(_faces(count)))
    corners = np.concatenate([np.column_stack([outside[5::10], np.full(6, z)]) for z in (-NUT_HALF, NUT_HALF)])
    spec.add_mesh(name="nut", uservert=corners.ravel())


def _hold(spec, name: str, holder: str, part: str, place, turned, active: bool = True) -> None:
    """Holds a part until this is switched off"""
    spec.add_equality(
        name=name, type=mujoco.mjtEq.mjEQ_WELD, objtype=mujoco.mjtObj.mjOBJ_BODY, name1=holder, name2=part,
        data=[0, 0, 0, *place, *turned, 1, 0], active=active, **STIFF,
    )  # fmt: skip
