#!/usr/bin/env python3
"""Writes a scene to test the conveyor network without arms: two lines with six bins each, all cubes of a bin in one colour.

    make_network_scene.py /tmp/cell/network [--seed 1]      # writes network.yaml and network.usda
"""

import argparse
import random
from pathlib import Path

import yaml
from make_shelf import BINS, COLORS, CORNER, CUBE, FLOOR, SHELF, SIZE, SOURCE, add_cube, open_bin, random_places
from pxr import Gf, Usd, UsdGeom

DESCRIPTION = Path(__file__).resolve().parents[1]
PLUGINS = DESCRIPTION.parents[1] / "isaacimi" / "examples" / "plugins"
URDF = "/ws/install/cell_description/share/cell_description/urdf"
NETWORK = DESCRIPTION.parent / "conveyor_control" / "config" / "network.yaml"
LINES = {"line1": (2.5, 4.0), "line2": (6.3, 4.0)}  # the foot of the bin arm of each line, in the map
PITCH, FIRST = 0.68, 2.65  # m, between the bins on a line, and where the first one stands
BELT = 0.75  # m, height


def network_robot() -> dict:
    """The entry of the conveyor network for the list of robots in a blueprint."""
    settings = yaml.safe_load(NETWORK.read_text())["/**"]["ros__parameters"]
    zones = settings["zones"]
    modules = [name for name, zone in zones.items() if zone.get("module")]
    barriers = {f"stop_{name}": 0.15 if name in modules else zone["width"] + 0.08 for name, zone in zones.items()}
    barriers.update({f"side_{name}": 0.15 for name in modules if "side_stop" in zones[name]})
    conveyor = {
        "belts": list(zones), "modules": modules, "barriers": barriers, "acceleration": 1.5,
        "lamps": [f"light_{zone}" for zone in settings["lights"]],
    }  # fmt: skip
    camera = {"link": "scan_camera", "frame_id": "scan_camera", "field_of_view": 28}
    return {
        "name": "network",
        "usd_path": f"{URDF}/conveyor_network.urdf",
        "prim_path": "/World/network",
        "position": [0.0, 0.0, 0.0],
        "orientation": [1, 0, 0, 0],
        "plugins": [{"class": "ConveyorPlugin", "params": conveyor}, {"class": "CameraPlugin", "params": camera}],
    }


def add_bin(stage, path: str, x: float, y: float, z: float) -> tuple[str, Gf.Matrix4d]:
    """Add an open bin with its long side along y. Returns the path of its mesh, and the frame of the mesh in the stage."""
    outer = UsdGeom.Xform.Define(stage, path)
    inner = UsdGeom.Xform.Define(stage, f"{path}/bin").GetPrim()
    inner.GetReferences().AddReference(str(SOURCE), f"{SHELF}/{BINS[0]}")
    mesh = stage.GetPrimAtPath(f"{path}/bin/euro_bin/node_/mesh_")
    open_bin(stage, mesh)
    cache = UsdGeom.XformCache()
    now = cache.GetLocalToWorldTransform(mesh)
    centre = Gf.Matrix4d().SetTranslate(-Gf.Vec3d(CORNER[0] + SIZE[0] / 2, CORNER[1] + SIZE[1] / 2, 0))
    turn = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), 90))
    place = Gf.Matrix4d().SetTranslate(Gf.Vec3d(x, y, z))
    goal = centre * Gf.Matrix4d().SetScale(0.001) * turn * place  # the mesh is in millimetres
    outer.AddTransformOp().Set(now.GetInverse() * goal)
    return str(mesh.GetPath()), goal


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="without a file extension")
    parser.add_argument("--seed", type=int, default=1)
    arguments = parser.parse_args()
    rng = random.Random(arguments.seed)
    arguments.output.parent.mkdir(parents=True, exist_ok=True)

    usd = arguments.output.with_suffix(".usda")
    usd.unlink(missing_ok=True)
    stage = Usd.Stage.CreateNew(str(usd))
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/Root").GetPrim())
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    colors = [color for color in COLORS for _ in range(4)]
    rng.shuffle(colors)
    bins, cubes = {}, 0
    for i, color in enumerate(colors):
        line, number = list(LINES)[i % 2], i // 2
        x, y = LINES[line]
        name = f"{line}_{number}_{color}"
        mesh, frame = add_bin(stage, f"/Root/{name}", x, y + FIRST - number * PITCH, BELT + 0.003)
        bins[name] = mesh.replace("/Root", "/World/bins", 1)
        for u, v, angle in random_places(rng, rng.randint(1, 4)):
            place = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d.ZAxis(), angle))
            place.SetTranslateOnly(Gf.Vec3d(u, v, FLOOR + CUBE / 2 + 1))
            add_cube(stage, f"/Root/cubes/{color}_{cubes}", place * frame, COLORS[color])
            cubes += 1
    stage.Save()

    robots = [network_robot()]
    robots[0]["plugins"].append({"class": "TruePositionPlugin", "params": {"frame_id": "map", "objects": bins}})
    for line, (x, y) in LINES.items():
        belt = {"belts": ["infeed"], "barriers": {"barrier_sorting": 0.6}}
        robots.append({
            "name": f"{line}/conveyor", "usd_path": f"{URDF}/conveyor_feeder.urdf", "prim_path": f"/World/{line}_conveyor",
            "position": [x, y, 0.0], "orientation": [1, 0, 0, 0], "plugins": [{"class": "ConveyorPlugin", "params": belt}],
        })  # fmt: skip
    scene = {
        "app": {"headless": False, "renderer": "RayTracedLighting", "livestream": False},
        "world": {"stage_units_in_meters": 1.0, "physics_dt": 0.01, "rendering_dt": 0.02, "clock_dt": 0.02},
        "robot_plugins": [
            {"filepath": str(PLUGINS / "conveyor_plugins.py"), "classes": ["ConveyorPlugin", "CameraPlugin"]},
            {"filepath": str(PLUGINS / "arm_plugins.py"), "classes": ["TruePositionPlugin"]},
        ],
        "scene": {
            "textures": str(DESCRIPTION / "textures" / "textures.yaml"),
            "environment": {"usd_path": str(DESCRIPTION / "scenes" / "floor.usda"), "prim_path": "/World/floor"},
            "props": [{"name": "bins", "usd_path": str(usd), "prim_path": "/World/bins"}],
            "robots": robots,
        },
    }
    arguments.output.with_suffix(".yaml").write_text(yaml.safe_dump(scene, sort_keys=False))
    print(f"{len(bins)} bins and {cubes} cubes with seed {arguments.seed}: {arguments.output}.yaml")


if __name__ == "__main__":
    main()
