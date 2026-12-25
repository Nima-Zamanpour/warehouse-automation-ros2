"""Finds cubes in the colour and depth pictures of a camera that looks straight down into a bin."""

from dataclasses import dataclass

import cv2
import numpy as np

CUBE = 0.05  # m
# Hue of each colour (OpenCV: 0-179). The bins themselves are orange, at about 7.
HUES = {"blue": (100, 130), "green": (45, 85), "yellow": (20, 35)}
MIN_SATURATION, MIN_VALUE = 100, 50
FLATNESS = 0.008  # m, how much the distance may change on the top side of a cube
ANGLES = range(0, 90, 6)  # degrees
BIN = (0.60, 0.40)  # m, its size along x and y of the camera, which looks at its middle
# Part of the square that has to show the cube. The second value is for a cube that stands tilted or is partly hidden: a
# try with it can fail, but the bin must not count as empty.
MIN_COVERED = (0.88, 0.3)


@dataclass
class Cube:
    color: str
    position: np.ndarray  # centre of the top side in the frame of the camera, in metres
    score: float


def find_cubes(color: np.ndarray, depth: np.ndarray, matrix: np.ndarray) -> list[Cube]:
    """The best cube of each colour, the highest one first. ``color`` is RGB, ``matrix`` the camera matrix."""
    cubes = []
    for name, mask in _color_masks(color, depth, matrix).items():
        if not mask.any():
            continue
        # Only the top side: the camera also sees the sides of the cubes, which are further away
        top = np.percentile(depth[mask], 2)
        mask &= depth < top + FLATNESS
        found = _fit_square(mask, CUBE * matrix[0, 0] / top)
        if found:
            u, v, score = found
            x, y = (u - matrix[0, 2]) / matrix[0, 0], (v - matrix[1, 2]) / matrix[1, 1]
            cubes.append(Cube(name, np.array([x * top, y * top, top]), score))
    return sorted(cubes, key=lambda cube: (round(cube.position[2] / CUBE), -cube.score))


def color_of_bin(color: np.ndarray, depth: np.ndarray, matrix: np.ndarray) -> str:
    """The most frequent colour of the cubes in a bin, or "none" if there are no cubes."""
    areas = {}
    for name, mask in _color_masks(color, depth, matrix).items():
        # Compare areas in square metres, as cubes that lie higher look larger
        areas[name] = float((depth[mask] ** 2).sum()) / (matrix[0, 0] * matrix[1, 1])
    best = max(areas, key=areas.get)
    return best if areas[best] > 0.2 * CUBE**2 else "none"


def _color_masks(color: np.ndarray, depth: np.ndarray, matrix: np.ndarray) -> dict[str, np.ndarray]:
    """The pixels of each colour inside the bin. Other things around it can have the same colour."""
    hsv = cv2.cvtColor(color, cv2.COLOR_RGB2HSV)
    v, u = np.indices(depth.shape)
    x, y = (u - matrix[0, 2]) * depth / matrix[0, 0], (v - matrix[1, 2]) * depth / matrix[1, 1]
    in_bin = (np.abs(x) < BIN[0] / 2) & (np.abs(y) < BIN[1] / 2)
    return {
        name: (cv2.inRange(hsv, (low, MIN_SATURATION, MIN_VALUE), (high, 255, 255)) > 0) & in_bin
        for name, (low, high) in HUES.items()
    }


def _fit_square(mask: np.ndarray, size: float):
    """Place a square of a given size (pixels) on the mask. Returns its centre and a score, or None.

    Cubes of one colour that touch each other form one area. The best square is therefore full inside, and has as little
    as possible of the same colour around it: this is a cube at the end of a group, and never the seam between two.
    """
    for covered in MIN_COVERED:
        best = _best_place(mask.astype(np.float32), size, covered)
        if best:
            return best
    return None


def _best_place(image: np.ndarray, size: float, covered: float):
    best = None
    for angle in ANGLES:
        inside = cv2.filter2D(image, -1, _square(size * 0.92, size, angle), borderType=cv2.BORDER_CONSTANT)
        if inside.max() < covered:
            continue
        larger = _square(size * 1.35, size, angle) > 0
        ring = larger & ~(_square(size * 1.1, size, angle) > 0)
        around = cv2.filter2D(image, -1, ring.astype(np.float32) / ring.sum(), borderType=cv2.BORDER_CONSTANT)
        score = np.where(inside >= covered, inside - 0.5 * around, -np.inf)
        # Several places are often equally good. Their mean is the centre.
        v, u = np.nonzero(score >= score.max() - 0.01)
        near = np.hypot(u - u[0], v - v[0]) < size / 2
        candidate = (float(u[near].mean()), float(v[near].mean()), float(score.max()))
        if best is None or candidate[2] > best[2]:
            best = candidate
    return best


def _square(side: float, size: float, angle: float) -> np.ndarray:
    """A filled, turned square. All squares for one ``size`` have the same shape. The sum is 1."""
    half = int(np.ceil(size))
    v, u = np.mgrid[-half : half + 1, -half : half + 1]
    cos, sin = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    square = (np.maximum(np.abs(cos * u + sin * v), np.abs(cos * v - sin * u)) <= side / 2).astype(np.float32)
    return square / square.sum()
