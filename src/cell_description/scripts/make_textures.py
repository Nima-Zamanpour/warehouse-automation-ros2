#!/usr/bin/env python3
"""Draws the images for src/cell_description/textures. They are part of the repository, so this is only for changes.

    make_textures.py

All images repeat without a seam. They are light grey, because the simulator multiplies them with a colour.
"""

from pathlib import Path

import cv2
import numpy as np

FOLDER = Path(__file__).resolve().parent.parent / "textures"
SIZE = 512
rng = np.random.default_rng(1)
rows, columns = np.mgrid[0:SIZE, 0:SIZE] / SIZE


def noise(cells_x: int, cells_y: int) -> np.ndarray:
    """Smooth random spots between -1 and 1, with so many of them in each direction."""
    values = rng.uniform(-1, 1, (cells_y, cells_x))
    values = np.pad(values, 2, mode="wrap")
    size = ((cells_x + 4) * SIZE // cells_x, (cells_y + 4) * SIZE // cells_y)
    big = cv2.resize(values, size, interpolation=cv2.INTER_CUBIC)
    left, top = 2 * SIZE // cells_x, 2 * SIZE // cells_y
    return big[top : top + SIZE, left : left + SIZE]


def clouds(cells: int = 4, layers: int = 5) -> np.ndarray:
    return sum(noise(cells * 2**i, cells * 2**i) / 2**i for i in range(layers)) / 2


def lines(positions, width: float, along: np.ndarray) -> np.ndarray:
    """1 on the lines, 0 elsewhere. ``along`` is the coordinate that the positions belong to."""
    distance = np.min([np.abs((along - p + 0.5) % 1 - 0.5) for p in positions], axis=0)
    return np.clip(1.5 - distance / width, 0, 1)


def scratches(number: int, strength: float) -> np.ndarray:
    image = np.zeros((SIZE, SIZE))
    for _ in range(number):
        start, angle, length = rng.uniform(0, SIZE, 2), rng.uniform(0, 2 * np.pi), rng.uniform(10, 60)
        end = start + length * np.array([np.cos(angle), np.sin(angle)])
        one = np.zeros((SIZE, SIZE), dtype=np.uint8)
        if (end > 0).all() and (end < SIZE).all():
            cv2.line(one, tuple(map(int, start)), tuple(map(int, end)), 255, 1, cv2.LINE_AA)
        image = np.maximum(image, one / 255 * rng.uniform(0.3, 1))
    return image * strength


def concrete():
    """Two by two slabs with joints."""
    slabs = np.kron(rng.uniform(-0.02, 0.02, (2, 2)), np.ones((SIZE // 2, SIZE // 2)))
    joints = np.maximum(lines([0, 0.5], 0.0022, rows), lines([0, 0.5], 0.0022, columns))
    return 0.90 + slabs + 0.07 * clouds(4) + 0.025 * noise(128, 128) - 0.03 * scratches(12, 1) - 0.32 * joints


def wall():
    """Panels of corrugated metal."""
    waves = np.cos(columns * 2 * np.pi * 8)
    return 0.88 + 0.09 * np.tanh(3 * waves) + 0.03 * clouds(2, 3) - 0.25 * lines([0], 0.003, rows)


def steel():
    """Paint with a few scratches."""
    return 0.93 + 0.05 * clouds(4) + 0.015 * noise(128, 128) - 0.16 * scratches(28, 1)


def aluminium():
    """Brushed along the image, with two grooves as in construction profiles."""
    brushed = 0.05 * noise(4, 256) + 0.03 * noise(16, 512)
    return 0.92 + brushed - 0.05 * lines([0.25, 0.75], 0.01, rows)


def wood():
    """Boards with grain."""
    bend = 0.03 * noise(4, 4)
    rings = np.sin((rows + bend) * 2 * np.pi * 14 + 3 * noise(2, 8))
    boards = np.kron(rng.uniform(-0.07, 0.07, (4, 1)), np.ones((SIZE // 4, SIZE)))
    return 0.84 + boards + 0.07 * rings + 0.05 * noise(8, 128) - 0.22 * lines([0, 0.25, 0.5, 0.75], 0.003, rows)


def cardboard():
    """Paper fibres over the waves inside."""
    return 0.91 + 0.025 * np.sin(columns * 2 * np.pi * 64) + 0.035 * clouds(4) + 0.03 * noise(64, 256)


def rubber():
    """Without anything that stands out, because the image does not move with the belt."""
    grain = noise(256, 256)
    return 0.80 + 0.14 * grain + 0.06 * clouds(8, 4)


def plastic():
    return 0.96 + 0.02 * clouds(4, 4) + 0.012 * noise(256, 256)


def rollers():
    """Small rollers in a plate, as in a sorting module."""
    x, y = (columns * 4) % 1 - 0.5, (rows * 4) % 1 - 0.5
    pocket = (np.abs(x) < 0.38) & (np.abs(y) < 0.30)
    roller = (np.abs(x) < 0.32) & (np.abs(y) < 0.22)
    image = np.where(pocket, 0.35, 0.80 + 0.04 * noise(64, 64))
    return np.where(roller, 0.55 + 0.45 * np.sqrt(np.clip(1 - (y / 0.23) ** 2, 0, 1)), image)


def hazard():
    """Yellow and black stripes, the only image with colours (blue, green, red)."""
    stripes = np.clip(np.sin((rows + columns) * 2 * np.pi * 2) * 12 + 0.5, 0, 1)[..., None]
    worn = (0.95 + 0.06 * clouds(4))[..., None]
    return (stripes * [0.05, 0.75, 0.97] + (1 - stripes) * [0.09, 0.09, 0.09]) * worn


def main() -> None:
    FOLDER.mkdir(exist_ok=True)
    for draw in (concrete, wall, steel, aluminium, wood, cardboard, rubber, plastic, rollers, hazard):
        image = np.round(np.clip(draw(), 0, 1) * 255).astype(np.uint8)
        cv2.imwrite(str(FOLDER / f"{draw.__name__}.png"), image, [cv2.IMWRITE_PNG_COMPRESSION, 9])


if __name__ == "__main__":
    main()
