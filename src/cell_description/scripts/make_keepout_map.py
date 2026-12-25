#!/usr/bin/env python3
"""Draws the keep-out maps: the one of isaacimi, with the arms and the conveyors added.

maps/cell_keepout is for the cell, and fleet_control/maps/warehouse_keepout for the factory.

The lidar only sees the legs of the conveyor. A carried shelf is so high that it would hit the belts.
"""

from pathlib import Path

import numpy as np
import yaml

SOURCE = Path(__file__).resolve().parents[3] / "isaacimi" / "examples" / "maps" / "warehouse_two_shelves_keepout"
SOURCES = Path(__file__).resolve().parents[2]
MAPS = SOURCES / "cell_description" / "maps"
NETWORK = SOURCES / "conveyor_control" / "config" / "network.yaml"
RESOLUTION, ORIGIN = 0.05, (-10.5, -9.2)  # of the source
CELL = [(2.1, 3.7, 2.9, 4.6), (2.1, 4.6, 3.1, 11.4), (1.2, 5.8, 2.1, 7.7)]  # x_min, y_min, x_max, y_max in metres


def factory() -> list:
    """The belts of the network, and a sorting line like the one of the cell at two places."""
    settings = yaml.safe_load(NETWORK.read_text())["/**"]["ros__parameters"]["zones"]
    areas = []
    for zone in settings.values():
        length, width = zone["length"] / 2 + 0.05, zone["width"] / 2 + 0.05
        if zone["yaw"] % 180:
            length, width = width, length
        areas.append((zone["x"] - length, zone["y"] - width, zone["x"] + length, zone["y"] + width))
    for shift in (0.0, 3.8):
        areas += [(2.1 + shift, 3.7, 2.9 + shift, 4.6), (2.1 + shift, 4.6, 3.1 + shift, 7.1)]
        areas.append((1.2 + shift, 5.8, 2.1 + shift, 7.7))
    areas.append((-5.3, 10.3, -4.7, 11.2))  # the storing arm
    areas += [(-6.5, 9.05, -6.3, 9.3), (-6.5, 11.5, -6.3, 11.7)]  # the masts of its cameras
    return areas


def main() -> None:
    draw(CELL, MAPS / "cell_keepout")
    draw(factory(), SOURCES / "fleet_control" / "maps" / "warehouse_keepout")


def draw(areas: list, output: Path) -> None:
    header, size, depth, pixels = SOURCE.with_suffix(".pgm").read_bytes().split(b"\n", 3)
    columns, rows = map(int, size.split())
    grid = np.frombuffer(pixels, dtype=np.uint8).reshape(rows, columns)[::-1].copy()  # row 0 is the top of the map
    for area in areas:
        x_min, y_min, x_max, y_max = (round((v - ORIGIN[i % 2]) / RESOLUTION) for i, v in enumerate(area))
        grid[y_min:y_max, x_min:x_max] = 0

    output.parent.mkdir(exist_ok=True)
    output.with_suffix(".pgm").write_bytes(b"\n".join([header, size, depth, grid[::-1].tobytes()]))
    text = SOURCE.with_suffix(".yaml").read_text()
    output.with_suffix(".yaml").write_text(text.replace(SOURCE.name, output.name), newline="\n")


if __name__ == "__main__":
    main()
