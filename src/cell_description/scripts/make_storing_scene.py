#!/usr/bin/env python3
"""Writes a scene to test the storing arm alone: an empty shelf, and six bins that already wait in the lanes.

    make_storing_scene.py /tmp/cell/storing [--seed 1]      # writes storing.yaml and storing.usda
"""

import argparse
import copy
import math
import random
from pathlib import Path

import yaml
from make_network_scene import BELT, DESCRIPTION, NETWORK, PLUGINS, URDF, add_bin, network_robot
from make_shelf import COLORS, CUBE, FLOOR, SHELF, SOURCE, add_cube, random_places
from pxr import Gf, Usd, UsdGeom

ARM = (-5.0, 10.65)  # in the map. It looks along -y.
PLACE = (-5.015, 9.14)  # of the shelf, as in warehouse.yaml
CAMERAS = {"shelf_camera": (-5.0, 9.17), "lane_camera": (-5.0, 11.60)}
WAITING = ["blue_d", "blue_c", "blue_b", "green_d", "green_c", "yellow_d"]  # zones with a bin
AT_BARRIER = -0.029  # m, from the middle of a zone to a bin that has stopped there


def storing_robots() -> list:
    """The arm and its two cameras."""
    cell = yaml.safe_load((DESCRIPTION / "scenes" / "cell.yaml").read_text())
    arm = copy.deepcopy(next(robot for robot in cell["scene"]["robots"] if robot["name"] == "bin_arm"))
    arm["name"], arm["prim_path"] = "storing/bin_arm", "/World/storing_bin_arm"
    arm["position"], arm["orientation"] = [*ARM, 0.0], [math.sqrt(0.5), 0, 0, -math.sqrt(0.5)]
    arm["plugins"] = [plugin for plugin in arm["plugins"] if plugin["class"] != "TruePositionPlugin"]
    robots = [arm]
    for name, position in CAMERAS.items():
        camera = {"link": "camera", "frame_id": "map", "width": 960, "height": 720, "field_of_view": 45}
        robots.append({
            "name": f"storing/{name}", "usd_path": f"{URDF}/camera_mast.urdf", "prim_path": f"/World/{name}",
            "position": [*position, 0.0], "orientation": [1, 0, 0, 0],
            "plugins": [{"class": "CameraPlugin", "params": camera}],
        })  # fmt: skip
    return robots


def add_empty_shelf(stage, path: str, x: float, y: float, yaw: float) -> str:
    """Returns the path of its mesh."""
    outer = UsdGeom.Xform.Define(stage, path)
    copy_ = stage.DefinePrim(f"{path}/shelf")
    copy_.GetReferences().AddReference(str(SOURCE), SHELF)
    for child in copy_.GetChildren():
        if child.GetName().startswith("euro_bin"):
            child.SetActive(False)
    source = Usd.Stage.Open(str(SOURCE))
    now = UsdGeom.XformCache().GetLocalToWorldTransform(source.GetPrimAtPath(SHELF))
    # In the file, the middle of this shelf is at (3.76, -2.78)
    to_middle = Gf.Matrix4d().SetTranslate(Gf.Vec3d(-3.76, 2.78, 0))
    turn = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), yaw))
    goal = now * to_middle * turn * Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, 0.005))
    local = UsdGeom.XformCache().GetLocalToWorldTransform(copy_)
    outer.AddTransformOp().Set(local.GetInverse() * goal)
    return f"{path}/shelf/Shelve_complete_v8/Shelve_complete_v8/Shelve_complete_v7/node_/mesh_"


def new_stage(path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(path))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Root").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    return stage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="without a file extension")
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--waiting", nargs="+", default=WAITING, help="zones with a bin")
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)
    usd = arguments.output.with_suffix(".usda")
    stage = new_stage(usd)
    # As exactly as a mobile robot puts it down
    x, y, yaw = PLACE[0] + rng.uniform(-0.02, 0.02), PLACE[1] + rng.uniform(-0.02, 0.02), -90 + rng.uniform(-1, 1)
    objects = {"shelf": add_empty_shelf(stage, "/Root/storing_shelf", x, y, yaw)}

    zones = yaml.safe_load(NETWORK.read_text())["/**"]["ros__parameters"]["zones"]
    cubes = 0
    for name in arguments.waiting:
        color, zone = name.partition("_")[0], zones[name]
        place = zone["x"] + rng.uniform(-0.01, 0.01), zone["y"] + AT_BARRIER
        objects[f"bin_{name}"], frame = add_bin(stage, f"/Root/{name}", *place, BELT + 0.003)
        for u, v, angle in random_places(rng, rng.randint(1, 4)):
            pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), angle))
            pose.SetTranslateOnly(Gf.Vec3d(u, v, FLOOR + CUBE / 2 + 1))
            add_cube(stage, f"/Root/cubes/{color}_{cubes}", pose * frame, COLORS[color])
            cubes += 1
    stage.Save()

    objects = {name: path.replace("/Root", "/World/bins", 1) for name, path in objects.items()}
    objects[""] = "/World/bins/cubes/*"
    network = network_robot()
    network["plugins"].append({"class": "TruePositionPlugin", "params": {"frame_id": "map", "objects": objects}})
    classes = {
        "conveyor_plugins.py": ["ConveyorPlugin", "CameraPlugin"],
        "arm_plugins.py": ["JointCommandPlugin", "SuctionPlugin", "TruePositionPlugin"],
        "joint_state_publisher_plugin.py": ["JointStatePublisherPlugin"],
    }
    scene = {
        "app": {"headless": False, "renderer": "RayTracedLighting", "livestream": False},
        "world": {"stage_units_in_meters": 1.0, "physics_dt": 0.01, "rendering_dt": 0.02, "clock_dt": 0.02},
        "robot_plugins": [{"filepath": str(PLUGINS / file), "classes": names} for file, names in classes.items()],
        "scene": {
            "textures": str(DESCRIPTION / "textures" / "textures.yaml"),
            "environment": {"usd_path": str(DESCRIPTION / "scenes" / "floor.usda"), "prim_path": "/World/floor"},
            "props": [{"name": "bins", "usd_path": str(usd), "prim_path": "/World/bins"}],
            "robots": [network, *storing_robots()],
        },
    }
    arguments.output.with_suffix(".yaml").write_text(yaml.safe_dump(scene, sort_keys=False))
    print(f"{len(arguments.waiting)} bins and {cubes} cubes with seed {arguments.seed}: {arguments.output}.yaml")


if __name__ == "__main__":
    main()
