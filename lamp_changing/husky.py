"""Clearpath Husky A200 with two UR5e arms, two Robotiq 2F-85 grippers and an Ouster OS1 lidar.

All robot models are real ones (see models/). Only the mount that lifts the arms, the mast and the flashlight are mine.
"""

import os
import subprocess
import tempfile
from pathlib import Path

import mujoco
import numpy as np
from bulb import GLASS, GLASS_AT
from isaacimi.mujoco_sim.urdf_import import ARMATURE, MAX_ERROR, load_arm, tune_motors

HERE = Path(__file__).resolve().parent
UR5E = HERE.parent / "wall_assembly/ur5e.urdf.xacro"  # the official UR5e, the wall project uses it too
BOX, CYLINDER, MESH = mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_CYLINDER, mujoco.mjtGeom.mjGEOM_MESH
SPOT = mujoco.mjtLightType.mjLIGHT_SPOT
YELLOW, DARK, STEEL = [0.95, 0.74, 0.08, 1], [0.13, 0.13, 0.14, 1], [0.62, 0.64, 0.67, 1]
SHOW = dict(contype=0, conaffinity=0, mass=0)
SOLID = dict(contype=1, conaffinity=0, mass=0)
WHEEL = 0.1651
BASE = WHEEL - 0.03282  # height of the Husky's own origin
PLATE = BASE + 0.224 + 0.0064  # top of its mounting plate
MOUNT = 0.40  # lifts both arms, so that they reach a lamp at 1.5 m
ARMS = {"left_": 0.2, "right_": -0.2}  # sideways from the middle
PADS = 0.145 + 0.0108  # from the flange to the middle of the finger pads


RACK = [(0.33, y) for y in (0.0, -0.09, -0.18, -0.27)]  # places for new bulbs, cap down
RACK_GLASS = 0.60  # height of the middle of their glass
BOX_AT, BOX_TOP = (-0.33, -0.26), 0.50  # for old bulbs

# for driving: both arms folded above the platform and below the lidar
STOWED = {"left_": [-0.06, -2.92, 2.74, -2.26, -1.57, 0], "right_": [0.06, -0.22, -2.74, -0.88, 1.57, 0]}


def _urdf():
    path = os.path.join(tempfile.gettempdir(), f"ur5e_{os.getpid()}.urdf")
    if not os.path.exists(path):
        subprocess.run(["xacro", str(UR5E), "-o", path], check=True)
    return path


def _mesh(spec, body, file, rgba, **where):
    name = Path(file).stem
    if name not in [m.name for m in spec.meshes]:
        spec.add_mesh(name=name, file=str(HERE / "models" / file))
    body.add_geom(type=MESH, meshname=name, rgba=rgba, **SHOW, **where)


def _look(back, right):
    """orientation of a camera from the direction behind it and the one to its right"""
    back, q = np.array(back) / np.linalg.norm(back), np.empty(4)
    mujoco.mju_mat2Quat(q, np.stack([right, np.cross(back, right), back], 1).ravel())
    return q


def _husky(spec, body):
    h = body.add_body(name="husky", pos=[0, 0, BASE])
    _mesh(spec, h, "husky_a200/meshes/base_link.stl", DARK)
    _mesh(spec, h, "husky_a200/meshes/top_chassis.stl", YELLOW)
    _mesh(spec, h, "husky_a200/meshes/top_plate.stl", STEEL, pos=[0, 0, 0.224])
    h.add_geom(type=BOX, pos=[0, 0, 0.225], size=[0.365, 0.295, 0.005], group=4, **SOLID)
    _mesh(spec, h, "husky_a200/meshes/bumper.obj", DARK, pos=[0.481, 0, 0.091])
    _mesh(spec, h, "husky_a200/meshes/bumper.obj", DARK, pos=[-0.481, 0, 0.091], quat=[0, 0, 0, 1])
    for x in (-0.256, 0.256):
        for y in (-0.2775, 0.2775):
            _mesh(spec, h, "husky_a200/meshes/outdoor.stl", DARK, pos=[x, y, 0.03282])


def _mount(body):
    top = PLATE + MOUNT
    m = body.add_body(name="mount")
    m.add_geom(type=BOX, pos=[0, 0, PLATE + MOUNT / 2], size=[0.08, 0.10, MOUNT / 2 - 0.015], rgba=STEEL, **SOLID)
    m.add_geom(type=BOX, pos=[0, 0, top - 0.015], size=[0.09, 0.29, 0.015], rgba=STEEL, **SOLID)
    m.add_geom(
        type=CYLINDER, pos=[-0.28, 0, (PLATE + 1.32) / 2], size=[0.018, (1.32 - PLATE) / 2, 0], rgba=DARK, **SOLID
    )
    m.add_geom(type=BOX, pos=[-0.25, 0, 1.24], size=[0.012, 0.06, 0.025], rgba=[0.9, 0.9, 0.85, 1], **SOLID)
    light = dict(pos=[-0.23, 0, 1.24], dir=[1, 0, 0.22], type=SPOT, cutoff=35, exponent=4, attenuation=[1, 0, 0.03])
    m.add_light(name="flash_mast", diffuse=[0.9, 0.87, 0.78], specular=[0.3] * 3, **light)


def _bulb_places(body):
    """a rack for new bulbs in front and a box for old ones at the back"""
    r, tip = body.add_body(name="rack"), RACK_GLASS + GLASS_AT
    top = tip - 0.002  # the cap does not touch the ground, the ring carries the glass
    r.add_geom(
        type=BOX, pos=[0.33, -0.135, (PLATE + top) / 2], size=[0.035, 0.175, (top - PLATE) / 2], rgba=DARK, **SOLID
    )
    ring = RACK_GLASS - np.sqrt((GLASS + 0.003) ** 2 - 0.024**2)
    for x, y in RACK:
        for a in np.arange(8) * np.pi / 4:
            for far, high in ((0.0172, tip + 0.022), (0.024, ring)):  # the inner rods keep the bulb upright
                p = [x + far * np.cos(a), y + far * np.sin(a)]
                rod = dict(fromto=[*p, top, *p, high], size=[0.003, 0, 0])
                r.add_geom(type=mujoco.mjtGeom.mjGEOM_CAPSULE, rgba=STEEL, **rod, **SOLID)
    b, (x, y) = body.add_body(name="box"), BOX_AT
    for dx, dy, sx, sy in (
        (0.06, 0, 0.004, 0.064),
        (-0.06, 0, 0.004, 0.064),
        (0, 0.06, 0.064, 0.004),
        (0, -0.06, 0.064, 0.004),
    ):
        wall = dict(pos=[x + dx, y + dy, (PLATE + BOX_TOP) / 2], size=[sx, sy, (BOX_TOP - PLATE) / 2])
        b.add_geom(type=BOX, rgba=YELLOW, **wall, **SOLID)
    b.add_geom(type=BOX, pos=[x, y, PLATE + 0.005], size=[0.06, 0.06, 0.005], rgba=DARK, **SOLID)


def _lidar(spec, body):
    b = body.add_body(name="lidar", pos=[-0.28, 0, 1.32 + 0.0225])
    for part, tint in (("base", STEEL), ("lidar", DARK), ("fins", STEEL)):
        _mesh(spec, b, f"ouster_os1/meshes/os1_{part}.obj", tint)
    b.add_site(name="lidar", pos=[0, 0, 0.0382])


def _tool(spec, flange, side):
    """gripper, RealSense D435 (a box of the real size) and flashlight"""
    g = mujoco.MjSpec.from_file(str(HERE / "models/robotiq_2f85/2f85.xml"))
    g.option.impratio = 1000  # as in the whole scene
    for b in g.bodies[1:]:
        b.gravcomp = 1
    for x in g.geoms:
        if "pad" in x.name:  # soft rubber flattens on round glass, so it also resists twisting
            x.condim, x.friction = 4, [0.7, 0.002, 0.0001]
    spec.attach(g, prefix=side + "gripper_", frame=flange.add_frame())
    flange.add_site(name=side + "grip", pos=[0, 0, PADS])
    # the fingers close along x, so the camera sits on y and looks past them
    t = flange.add_body(name=side + "head", quat=[np.sqrt(0.5), 0, 0, np.sqrt(0.5)], gravcomp=1)
    t.add_geom(type=BOX, pos=[0.050, 0, 0.012], size=[0.040, 0.020, 0.004], rgba=STEEL, **SHOW)
    t.add_geom(type=BOX, pos=[0.082, 0, 0.026], size=[0.0125, 0.045, 0.0125], rgba=[0.75, 0.76, 0.78, 1], **SHOW)
    aim = np.array([-0.082, 0, 0.21])
    t.add_camera(name=side + "camera", pos=[0.082, 0, 0.040], quat=_look(-aim, [0, 1.0, 0]), fovy=42)
    for y in (-0.062, 0.062):
        t.add_geom(type=CYLINDER, pos=[0.080, y, 0.028], size=[0.013, 0.022, 0], rgba=DARK, **SHOW)
        light = dict(pos=[0.080, y, 0.055], dir=[-0.080, -y, 0.21], type=SPOT, cutoff=30, exponent=6)
        color = dict(diffuse=[0.55, 0.53, 0.48], specular=[0.2] * 3, attenuation=[1, 0, 0.05])
        t.add_light(name=f"{side}flash{'+' if y > 0 else '-'}", **light, **color)


def add_robot(spec, at, yaw):
    """Returns the names of the six joints of an arm, without the side in front."""
    body = spec.worldbody.add_body(name="robot", pos=[*at, 0], quat=[np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
    _husky(spec, body)
    _mount(body)
    _bulb_places(body)
    _lidar(spec, body)
    for side, y in ARMS.items():
        child, arm = load_arm(_urdf())
        for link, tint in arm.colors.items():
            for g in child.body(link).geoms:
                g.rgba = tint
        for g in child.geoms:  # an arm touches everything, also itself, but not the links right next to each other
            g.contype, g.conaffinity = {"left_": 2, "right_": 4}[side], 7
        for b in child.bodies[1:]:
            b.gravcomp = 1
        spec.attach(child, prefix=side, frame=body.add_frame(pos=[0, y, PLATE + MOUNT]))
        spec.add_exclude(bodyname1=side + "base_link_inertia", bodyname2=side + "shoulder_link")
        _tool(spec, spec.body(side + "tool0"), side)
        _motors(spec, arm, side)
    return list(arm.joints)


def _motors(spec, arm, side):
    """Position control with the torque limits of the UR5e, and the force and torque sensor in its wrist"""
    for name, effort in arm.joints.items():
        joint = spec.joint(side + name)
        joint.armature, joint.actfrclimited = ARMATURE, 0
        motor = spec.add_actuator(name=side + name, target=side + name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        motor.gaintype, motor.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        motor.gainprm[0], motor.biasprm[1] = 1.0, -effort / MAX_ERROR
        motor.forcelimited, motor.forcerange = 1, [-effort, effort]
    spec.body(side + "tool0").add_site(name=side + "wrist")
    for kind in ("FORCE", "TORQUE"):
        sensor = getattr(mujoco.mjtSensor, f"mjSENS_{kind}")
        spec.add_sensor(name=side + kind.lower(), type=sensor, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=side + "wrist")


def tune(model, names):
    for side in ARMS:
        tune_motors(model, side, names)
