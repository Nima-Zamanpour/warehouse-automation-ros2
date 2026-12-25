"""Measures where bins and shelves stand, with depth pictures of cameras that look straight down."""

import math

import numpy as np

BIN = (0.60, 0.40)  # m, outer size of a bin at its rim
SHELF = (0.67, 0.90)  # m, outer size of the top level of a shelf along its x and y
SIZE_ERROR = 0.03  # m, a larger difference means that this is something else
SLICE = 0.01  # m
MIN_POINTS = 3  # in a slice


def points_in_camera(depth: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """All pixels as (N, 3) points in the frame of the camera, whose z axis points along the view."""
    v, u = np.indices(depth.shape)
    points = np.stack(
        [(u - matrix[0, 2]) * depth / matrix[0, 0], (v - matrix[1, 2]) * depth / matrix[1, 1], depth], axis=-1
    )
    return points[np.isfinite(depth) & (depth > 0)]


def find_rectangle(points: np.ndarray, expected, size, heights, reach: float):
    """Find a rectangle seen from above. Returns its (x, y, yaw), or None.

    ``points`` are (N, 3) in a frame with z up. Only points between the two ``heights`` count, and only those closer to
    the ``expected`` (x, y, yaw) than half the size plus ``reach``. ``size`` is the length along x and y of the object.
    """
    points = points[(points[:, 2] > heights[0]) & (points[:, 2] < heights[1]), :2]
    x, y, yaw = expected
    points = _local(points, x, y, yaw)
    points = points[(np.abs(points) < np.array(size) / 2 + reach).all(axis=1)]
    x, y, turn = 0.0, 0.0, 0.0
    for _ in range(4):  # each time, the sides are a little better aligned with the slices
        local = _local(points, x, y, turn)
        sides = [_side(local, axis, end) for axis in (0, 1) for end in (-1, 1)]
        if any(side is None for side in sides):
            return None
        (back, a), (front, b), (right, c), (left, d) = sides
        # Along x, the sides that are parallel to y turn the other way
        slope = np.median([-a, -b, c, d])
        middle = np.array([(back + front) / 2, (right + left) / 2])
        x, y = np.array([x, y]) + _rotation(turn) @ middle
        turn += math.atan(slope)
    if abs(front - back - size[0]) > SIZE_ERROR or abs(left - right - size[1]) > SIZE_ERROR:
        return None
    x, y = np.array(expected[:2]) + _rotation(yaw) @ (x, y)
    return float(x), float(y), float(yaw + turn)


def _rotation(angle: float) -> np.ndarray:
    return np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])


def _local(points: np.ndarray, x: float, y: float, yaw: float) -> np.ndarray:
    return (points - (x, y)) @ _rotation(yaw)


def _side(points: np.ndarray, axis: int, end: int):
    """One side of the rectangle: its place along ``axis``, and its slope. ``end`` is 1 for the far side.

    The median over many slices ignores small parts that stick out, such as a hook at a leg.
    """
    across = points[:, 1 - axis]
    limit = np.abs(across).max(initial=0) * 0.85  # not the corners
    slices = np.floor(across / SLICE).astype(int)
    places, edges = [], []
    for number in range(int(-limit / SLICE), int(limit / SLICE)):
        values = np.sort(end * points[slices == number, axis])
        if len(values) >= MIN_POINTS:
            places.append((number + 0.5) * SLICE)
            edges.append(end * values[-MIN_POINTS])
    if len(places) < 10:
        return None
    places, edges = np.array(places), np.array(edges)
    # Theil-Sen: the median of the slopes between all pairs
    i, j = np.triu_indices(len(places), k=len(places) // 4)
    slope = np.median((edges[j] - edges[i]) / (places[j] - places[i]))
    return float(np.median(edges - slope * places)), float(slope)
