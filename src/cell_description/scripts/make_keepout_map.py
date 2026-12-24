#!/usr/bin/env python3
"""Draws maps/cell_keepout: the keep-out map of isaacimi, with the bin arm and its table added.

The lidar only sees the foot of the table. A carried shelf is so high that it would hit the table top.
"""

from pathlib import Path

import numpy as np

SOURCE = Path(__file__).resolve().parents[3] / "isaacimi" / "examples" / "maps" / "warehouse_two_shelves_keepout"
MAPS = Path(__file__).resolve().parents[1] / "maps"
RESOLUTION, ORIGIN = 0.05, (-10.5, -9.2)  # of the source
STATION = (2.1, 2.5, 2.9, 4.3)  # x_min, y_min, x_max, y_max in metres


def main() -> None:
    header, size, depth, pixels = SOURCE.with_suffix(".pgm").read_bytes().split(b"\n", 3)
    columns, rows = map(int, size.split())
    grid = np.frombuffer(pixels, dtype=np.uint8).reshape(rows, columns)[::-1].copy()  # row 0 is the top of the map
    x_min, y_min, x_max, y_max = (round((v - ORIGIN[i % 2]) / RESOLUTION) for i, v in enumerate(STATION))
    grid[y_min:y_max, x_min:x_max] = 0

    MAPS.mkdir(exist_ok=True)
    (MAPS / "cell_keepout.pgm").write_bytes(b"\n".join([header, size, depth, grid[::-1].tobytes()]))
    text = SOURCE.with_suffix(".yaml").read_text()
    (MAPS / "cell_keepout.yaml").write_text(text.replace(SOURCE.name, "cell_keepout"), newline="\n")


if __name__ == "__main__":
    main()
