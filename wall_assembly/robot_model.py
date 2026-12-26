"""A mobile robot: a platform with a tray, a UR5e, a gripper for rods or for nuts, and two cameras."""

import os
import subprocess
import tempfile

import mujoco
import numpy as np
from isaacimi.mujoco_sim.urdf_import import ARMATURE, MAX_ERROR, load_arm
from scene import (
    BOX, CYLINDER, DARK, FIXER, HOLES, INSERTER, INTO_WALL, NO_CONTACT, NUT_FLAT, NUT_HALF, ONLY_NUTS, ONLY_RODS,
    ROD_RADIUS, TRAY, nut_in_tray,
)  # fmt: skip

MOUNT = np.array([0.06, 0.05, 0.43])  # of the arm on the platform
ROD_GRIP, ROD_TIP = 0.115, 0.21  # m, from the flange to the middle of the fingers and to the tip of a rod
NUT_TIP = 0.143  # m, from the flange to the front of a nut
SPIN_TORQUE = 0.5  # Nm, then the nut is tight. With more than 1 Nm, the motor would twist it out of the fingers.
CAMERAS = ("camera_above", "camera_side")
GRAY = [0.22, 0.24, 0.27, 1]
PAD = {
    "type": BOX, "friction": [1.0, 0.02, 0.001], "condim": 4, "priority": 2, "mass": 0.02, "solref": [0.004, 1],
    "rgba": [0.12, 0.13, 0.15, 1],
}  # fmt: skip
# Smooth, so the nut slides back into its corners. With more friction it would move out of the fingers bit by bit while the
# arm swings, because the simulator moves a loose part straight ahead in every time step.
SOCKET = PAD | {"friction": [0.3, 0.02, 0.001]}


def add_robot(spec, robot: str) -> list[str]:
    """Returns the names of the joints of the arm, without the name of the robot"""
    base = spec.worldbody.add_body(name=f"{robot}platform", pos=[0, 0, 0])
    for name, kind, axis in (("x", "SLIDE", [1, 0, 0]), ("y", "SLIDE", [0, 1, 0]), ("yaw", "HINGE", [0, 0, 1])):
        base.add_joint(name=f"{robot}base_{name}", type=getattr(mujoco.mjtJoint, f"mjJNT_{kind}"), axis=axis)
        # The wheels hold the robot in its place, like brakes that give way a little
        drive = spec.add_actuator(
            name=f"{robot}base_{name}", target=f"{robot}base_{name}", trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
        )  # fmt: skip
        drive.gainprm[0], drive.biasprm[1], drive.biasprm[2] = 1.5e5, -1.5e5, -7e3
    paint = [0.93, 0.94, 0.95, 1] if robot == INSERTER else [0.30, 0.62, 0.45, 1]
    base.add_geom(type=BOX, pos=[0, 0, 0.24], size=[0.38, 0.26, 0.15], rgba=paint, mass=80, **NO_CONTACT)
    for z, size in ((0.40, [0.36, 0.24, 0.03]), (0.10, [0.39, 0.27, 0.02])):
        base.add_geom(type=BOX, pos=[0, 0, z], size=size, rgba=DARK, mass=1, **NO_CONTACT)
    for x in (-0.23, 0.23):
        for y in (-0.26, 0.26):
            base.add_geom(
                type=CYLINDER, pos=[x, y, 0.085], size=[0.085, 0.03, 0], quat=INTO_WALL, rgba=DARK, mass=1, **NO_CONTACT
            )
    for z, radius, color in ((0.46, 0.045, DARK), (0.465, 0.046, [0.1, 0.75, 0.9, 1])):  # a lidar, only for the looks
        size = [radius, 0.03 if color is DARK else 0.008, 0]
        base.add_geom(type=CYLINDER, pos=[0.29, -0.15, z], size=size, rgba=color, mass=0.1, **NO_CONTACT)
    base.add_geom(
        type=BOX, pos=TRAY + [0, 0, 0.012], size=[0.09, 0.14, 0.012], rgba=[0.35, 0.38, 0.42, 1], mass=1, **NO_CONTACT
    )
    if robot == FIXER:
        for i in range(HOLES):
            pin = nut_in_tray(i)
            pin[2] = TRAY[2] + 0.024 + 0.012
            base.add_geom(type=CYLINDER, pos=pin, size=[0.009, 0.012, 0], rgba=DARK, mass=0.01, **NO_CONTACT)
            foot = pin - [0, 0, 0.006]
            base.add_geom(type=CYLINDER, pos=foot, size=[0.016, 0.006, 0], rgba=DARK, mass=0.01, **NO_CONTACT)
    return _add_arm(spec, base, robot)


def _add_arm(spec, base, robot: str) -> list[str]:
    """The same motors as in the simulator of the warehouse (isaacimi), but on a base that moves"""
    child, arm = load_arm(_urdf())
    prefix = f"{robot}arm_"
    for geom in child.geoms:
        geom.contype, geom.conaffinity = 1, 0  # touches the wall, but not the robot itself or the rods
    for link, color in arm.colors.items():
        for geom in child.body(link).geoms:
            geom.rgba = color
    for body in child.bodies[1:]:
        body.gravcomp = 1.0  # the controllers of real arms compensate for their own weight
    turned = [np.cos(np.pi / 4), 0, 0, np.sin(np.pi / 4)]  # the arm looks at the wall
    spec.attach(child, prefix=prefix, frame=base.add_frame(pos=MOUNT, quat=turned))
    for name, effort in arm.joints.items():
        joint = spec.joint(prefix + name)
        joint.armature, joint.actfrclimited = ARMATURE, 0
        motor = spec.add_actuator(
            name=prefix + name, target=prefix + name, trntype=mujoco.mjtTrn.mjTRN_JOINT,
            gaintype=mujoco.mjtGain.mjGAIN_FIXED, biastype=mujoco.mjtBias.mjBIAS_AFFINE,
        )  # fmt: skip
        motor.gainprm[0], motor.biasprm[1] = 1.0, -effort / MAX_ERROR
        motor.forcelimited, motor.forcerange = 1, [-effort, effort]
    flange = spec.body(prefix + "tool0")
    if robot == INSERTER:
        _add_rod_gripper(spec, flange, robot)
        _add_cameras(flange, robot, ROD_TIP, 0.06)
    else:
        _add_nut_gripper(spec, flange, robot)
        _add_cameras(flange, robot, NUT_TIP, 0.0)
    return list(arm.joints)


def _add_rod_gripper(spec, flange, robot: str) -> None:
    """Two fingers. Each has a V-shaped groove, so a round rod always ends up in the middle."""
    flange.add_geom(type=BOX, pos=[0, 0, 0.035], size=[0.05, 0.032, 0.035], rgba=GRAY, mass=0.6, **NO_CONTACT)
    flange.add_site(name=f"{robot}tip", pos=[0, 0, ROD_TIP])
    pad = 0.004
    for side, finger in _add_fingers(spec, flange, robot):
        finger.add_geom(
            type=BOX, pos=[side * 0.030, 0, 0.10], size=[0.007, 0.012, 0.032], rgba=GRAY, mass=0.1, **NO_CONTACT
        )
        for turn in (-1, 1):
            angle = turn * np.pi / 4 + (0 if side > 0 else np.pi)
            finger.add_geom(
                pos=[(ROD_RADIUS + pad) * np.cos(angle), (ROD_RADIUS + pad) * np.sin(angle), ROD_GRIP],
                quat=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)], size=[pad, 0.009, 0.015], **PAD, **ONLY_RODS,
            )  # fmt: skip


def _add_nut_gripper(spec, flange, robot: str) -> None:
    """Two fingers, each like one half of a hexagonal socket. A motor spins them without an end, like a nut runner. They
    are turned by 45 degrees, so that they never hide the nut from the cameras. The rod has space between them."""
    flange.add_geom(type=CYLINDER, pos=[0, 0, 0.02], size=[0.038, 0.02, 0], rgba=GRAY, mass=0.5, **NO_CONTACT)
    flange.add_site(name=f"{robot}tip", pos=[0, 0, NUT_TIP])
    spinner = flange.add_body(name=f"{robot}spinner", quat=[np.cos(np.pi / 8), 0, 0, np.sin(np.pi / 8)], gravcomp=1.0)
    spinner.add_joint(
        name=f"{robot}spin", type=mujoco.mjtJoint.mjJNT_HINGE, axis=[0, 0, 1], armature=0.002, damping=0.002
    )
    spinner.add_geom(type=BOX, pos=[0, 0, 0.055], size=[0.045, 0.022, 0.014], rgba=GRAY, mass=0.3, **NO_CONTACT)
    _add_motor(spec, f"{robot}spin", stiffness=20, damping=0.8, limit=SPIN_TORQUE)
    pad = 0.004
    for side, finger in _add_fingers(spec, spinner, robot):
        x = side * (NUT_FLAT + 2 * pad + 0.005)
        finger.add_geom(type=BOX, pos=[x, 0, 0.103], size=[0.005, 0.010, 0.036], rgba=GRAY, mass=0.1, **NO_CONTACT)
        for turn in (-1, 1):
            angle = turn * np.pi / 6 + (0 if side > 0 else np.pi)
            away = NUT_FLAT + pad
            finger.add_geom(
                pos=[away * np.cos(angle), away * np.sin(angle), NUT_TIP - NUT_HALF - 0.001],
                quat=[np.cos(angle / 2), 0, 0, np.sin(angle / 2)], size=[pad, 0.008, 0.007], **SOCKET, **ONLY_NUTS,
            )  # fmt: skip
        # A shoulder behind the nut, so it cannot slide back when it hits the rod. The rod still fits between them.
        behind = [side * 0.0183, 0, NUT_TIP - 2 * NUT_HALF - 0.0042]
        finger.add_geom(pos=behind, size=[0.0038, 0.010, 0.003], **SOCKET, **ONLY_NUTS)


def _add_fingers(spec, body, robot: str) -> list:
    fingers = []
    for side, name in ((1, "right"), (-1, "left")):
        finger = body.add_body(name=f"{robot}finger_{name}", gravcomp=1.0)
        finger.add_joint(
            name=f"{robot}finger_{name}", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[side, 0, 0], range=[-0.004, 0.025],
            limited=1, armature=0.2, damping=20,
        )  # fmt: skip
        _add_motor(spec, f"{robot}finger_{name}", stiffness=4e4, damping=100, limit=120)
        fingers.append((side, finger))
    # Both fingers always move by the same amount, as in a real gripper with one motor
    spec.add_equality(
        name=f"{robot}fingers", type=mujoco.mjtEq.mjEQ_JOINT, objtype=mujoco.mjtObj.mjOBJ_JOINT,
        name1=f"{robot}finger_left", name2=f"{robot}finger_right", data=[0, 1] + [0] * 10, solref=[0.004, 1],
    )  # fmt: skip
    return fingers


def _add_motor(spec, joint: str, stiffness: float, damping: float, limit: float) -> None:
    """A motor that moves a joint to a position"""
    motor = spec.add_actuator(
        name=joint, target=joint, trntype=mujoco.mjtTrn.mjTRN_JOINT, gaintype=mujoco.mjtGain.mjGAIN_FIXED,
        biastype=mujoco.mjtBias.mjBIAS_AFFINE,
    )  # fmt: skip
    motor.gainprm[0], motor.biasprm[1], motor.biasprm[2] = stiffness, -stiffness, -damping
    motor.forcelimited, motor.forcerange = 1, [-limit, limit]


def _add_cameras(flange, robot: str, tip: float, height: float) -> None:
    """Both look at the front of the held part. The one above sees errors to the left and right, the other one up and
    down."""
    for name, eye in zip(CAMERAS, ([0, -0.15, height], [-0.15, 0, height])):
        back = np.array(eye) - [0, 0, tip + 0.03]
        back /= np.linalg.norm(back)
        right = np.cross([0, -1.0, 0], back)  # up in the picture is up in the world
        right /= np.linalg.norm(right)
        quat = np.empty(4)
        mujoco.mju_mat2Quat(quat, np.stack([right, np.cross(back, right), back], axis=1).ravel())
        flange.add_camera(name=robot + name, pos=eye, fovy=44, quat=quat)
        flange.add_geom(
            type=BOX, pos=np.array(eye) + 0.022 * back, quat=quat, size=[0.014, 0.014, 0.018], rgba=DARK, mass=0.05,
            **NO_CONTACT,
        )  # fmt: skip


def _urdf() -> str:
    path = os.path.join(tempfile.gettempdir(), f"ur5e_{os.getpid()}.urdf")
    if not os.path.exists(path):
        source = os.path.join(os.path.dirname(os.path.abspath(__file__)), "ur5e.urdf.xacro")
        subprocess.run(["xacro", source, "-o", path], check=True)
    return path
