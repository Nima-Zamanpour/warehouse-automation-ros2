#!/usr/bin/env python3
"""Writes the scene of the whole factory: warehouse, shelves, mobile robots, sorting lines, network and storing arm.

    # Writes factory.yaml and factory.usda
    make_factory_scene.py /tmp/cell/factory [--seed 1] [--arms false] [--two-arms line1]
"""

import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml
from make_network_scene import DESCRIPTION, LINES, PLUGINS, URDF, network_robot
from make_storing_scene import PLACE, add_empty_shelf, new_stage, storing_robots
from second_arm import second_arm, second_boxes

ISAACIMI = DESCRIPTION.parents[1] / "isaacimi" / "examples"
WAREHOUSE = DESCRIPTION.parent / "fleet_control" / "config" / "warehouse.yaml"
SHELVES = {"stock1": "shelf_group/shelf_with_bins_04", "stock2": "second/shelf"}  # by their first place
OFFSET = (0.8, 0.0, 0.005)  # of the shelf file in the map


def mobile_robots(cell: dict) -> list:
    """The mobile robot of cell.yaml, once for each home in warehouse.yaml."""
    template = next(robot for robot in cell["scene"]["robots"] if robot["name"] == "evorobot")
    robots = []
    for name, home in yaml.safe_load(WAREHOUSE.read_text())["homes"].items():
        robot = _rename(copy.deepcopy(template), name)
        robot["usd_path"] = str(ISAACIMI / "robots" / Path(template["usd_path"]).name)
        robot["position"] = [home["x"], home["y"], 0.02]
        robots.append(robot)
    return robots


def _rename(value, name: str):
    """Replace the robot name at the start of names, frames and prim paths."""
    if isinstance(value, dict):
        return {key: _rename(entry, name) for key, entry in value.items()}
    if isinstance(value, list):
        return [_rename(entry, name) for entry in value]
    if isinstance(value, str):
        for prefix in ("/World/evorobot", "evorobot"):
            if value == prefix or value.startswith(prefix + "/"):
                return value.replace("evorobot", name, 1)
    return value


def line_robots(cell: dict, line: str, position: tuple, arms: bool, two_arms: bool) -> list:
    """Conveyor, bin arm and sorter of cell.yaml for one line."""
    x, y = position
    robots = []
    for name, (dx, dy) in {"conveyor": (0.0, 0.0), "bin_arm": (0.0, 0.0), "sorter": (-0.55, 2.7)}.items():
        if name != "conveyor" and not arms:
            continue
        robot = copy.deepcopy(next(robot for robot in cell["scene"]["robots"] if robot["name"] == name))
        robot["name"], robot["prim_path"] = f"{line}/{name}", f"/World/{line}_{name}"
        robot["position"] = [x + dx, y + dy, 0.0]
        robot["plugins"] = [plugin for plugin in robot["plugins"] if plugin["class"] != "TruePositionPlugin"]
        if name == "conveyor":
            robot["usd_path"] = f"{URDF}/conveyor_line{'_two_arms' if two_arms else ''}.urdf"
            robot["plugins"][0]["params"] = {"belts": ["infeed"], "barriers": {"barrier_sorting": 0.6}}
        robots.append(robot)
        if name == "sorter" and two_arms:
            robots.append(second_arm(robot, f"{line}/sorter2", f"/World/{line}_sorter2", position))
    return robots


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="without a file extension")
    parser.add_argument("--seed", default="1")
    parser.add_argument("--arms", choices=["true", "false"], default="true")
    parser.add_argument("--two-arms", default="", help="line1: two sorting arms there, and many cubes in its bins")
    arguments = parser.parse_args()
    if arguments.two_arms not in ("", "line1"):
        parser.error("only line1 can have two sorting arms")
    usd = arguments.output.with_suffix(".usda")
    make_shelf = Path(__file__).with_name("make_shelf.py")
    command = [sys.executable, str(make_shelf), str(usd), "--seed", arguments.seed, "--second"]
    if arguments.two_arms:
        command.append("--many")
    subprocess.run(command, check=True)

    cell = yaml.safe_load((DESCRIPTION / "scenes" / "cell.yaml").read_text())
    for entry in cell["robot_plugins"]:
        entry["filepath"] = str(PLUGINS / Path(entry["filepath"]).name)
    network = network_robot()
    mesh = "Shelve_complete_v8/Shelve_complete_v8/Shelve_complete_v7/node_/mesh_"
    frames = {name: f"/World/shelf/{path}/shelf_with_bins" for name, path in SHELVES.items()}
    objects = {f"shelf_{name}": f"{path}/{mesh}" for name, path in frames.items()}
    for name, path in frames.items():
        for i, bin_name in enumerate(["euro_bin", *(f"euro_bin_0{k}" for k in range(1, 6))]):
            objects[f"bin_{name}_{i}"] = f"{path}/{bin_name}/euro_bin/node_/mesh_"
    objects[""] = "/World/shelf/cubes/*"
    if arguments.arms == "true":
        # The first shelf to fill. Without it, the lanes could be full before one of the other shelves is empty.
        empty = usd.with_name(f"{usd.stem}_empty_shelf.usda")
        stage = new_stage(empty)
        objects["shelf_storing"] = add_empty_shelf(stage, "/Root/shelf", *PLACE, -90).replace("/Root", "/World/empty", 1)
        stage.Save()
    network["plugins"].append({"class": "TruePositionPlugin", "params": {"frame_id": "map", "objects": objects}})

    robots = [*mobile_robots(cell), network]
    props = [{"name": "shelf_group", "usd_path": str(usd), "prim_path": "/World/shelf", "position": list(OFFSET)}]
    if arguments.arms == "true":
        robots += storing_robots()
        props.append({"name": "empty_shelf", "usd_path": str(empty), "prim_path": "/World/empty"})
    for line, position in LINES.items():
        two_arms = line == arguments.two_arms and arguments.arms == "true"
        robots += line_robots(cell, line, position, arguments.arms == "true", two_arms)
        boxes = str(DESCRIPTION / "scenes" / "boxes.usda")
        props.append(
            {"name": f"{line}_boxes", "usd_path": boxes, "prim_path": f"/World/{line}_boxes", "position": [*position, 0.0]}
        )
        if two_arms:
            props.append(second_boxes(boxes, f"{line}_boxes2", f"/World/{line}_boxes2", position))
    environment = str(ISAACIMI / "environments" / Path(cell["scene"]["environment"]["usd_path"]).name)
    cell["scene"] = {
        "textures": str(DESCRIPTION / "textures" / "textures.yaml"),
        "environment": {"usd_path": environment, "prim_path": "/World/environment"}, "props": props, "robots": robots,
    }  # fmt: skip
    arguments.output.with_suffix(".yaml").write_text(yaml.safe_dump(cell, sort_keys=False))
    print(f"{len(robots)} robots: {arguments.output}.yaml")


if __name__ == "__main__":
    main()
