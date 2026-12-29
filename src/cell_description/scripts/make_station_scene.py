#!/usr/bin/env python3
"""Writes the station with two sorting arms, and its shelf with many cubes in each bin.

    make_station_scene.py /tmp/cell/station_two_arms.yaml [--seed 1]      # also writes /tmp/cell/shelf.usda
"""

import argparse
import subprocess
import sys
from pathlib import Path

import yaml
from second_arm import second_arm, second_boxes

SCENES = Path(__file__).resolve().parents[1] / "scenes"


def absolute(value):
    """Paths in station.yaml begin at its folder."""
    if isinstance(value, dict):
        return {
            key: str((SCENES / entry).resolve()) if key in ("filepath", "usd_path", "textures") else absolute(entry)
            for key, entry in value.items()
        }
    return [absolute(entry) for entry in value] if isinstance(value, list) else value


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", default="1")
    arguments = parser.parse_args()

    station = absolute(yaml.safe_load((SCENES / "station.yaml").read_text()))
    scene = station["scene"]
    shelf = next(prop["usd_path"] for prop in scene["props"] if prop["name"] == "shelf")
    make_shelf = Path(__file__).with_name("make_shelf.py")
    command = [sys.executable, str(make_shelf), shelf, "--seed", arguments.seed, "--shelves", "one", "--many"]
    subprocess.run(command, check=True)

    conveyor = next(robot for robot in scene["robots"] if robot["name"] == "conveyor")
    conveyor["usd_path"] = conveyor["usd_path"].replace("conveyor.urdf", "conveyor_two_arms.urdf")
    sorter = next(robot for robot in scene["robots"] if robot["name"] == "sorter")
    scene["robots"].append(second_arm(sorter, "sorter2", "/World/sorter2", (0.0, 0.0)))
    scene["props"].append(second_boxes(str(SCENES / "boxes.usda"), "boxes2", "/World/boxes2", (0.0, 0.0)))
    arguments.output.write_text(yaml.safe_dump(station, sort_keys=False))
    print(f"{len(scene['robots'])} robots: {arguments.output}")


if __name__ == "__main__":
    main()
