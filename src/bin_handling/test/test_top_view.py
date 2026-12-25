"""Tests the measurement from above with points on the rim of a box."""

import math

import numpy as np
import pytest
from bin_handling.top_view import BIN, SHELF, find_rectangle, points_in_camera


def rim(pose, size, height=1.0, width=0.02, step=0.004) -> np.ndarray:
    """Points on the rim of an open box, as a depth camera sees it from above."""
    u, v = np.meshgrid(*(np.arange(-length / 2, length / 2 + step / 2, step) for length in size))
    edge = (np.abs(u) > size[0] / 2 - width) | (np.abs(v) > size[1] / 2 - width)
    u, v = u[edge], v[edge]
    x, y, yaw = pose
    cos, sin = math.cos(yaw), math.sin(yaw)
    return np.stack([x + cos * u - sin * v, y + sin * u + cos * v, np.full(u.shape, height)], axis=1)


@pytest.mark.parametrize("size", [BIN, SHELF])
@pytest.mark.parametrize("pose", [(1.0, 2.0, 0.0), (1.02, 1.97, 0.05), (0.98, 2.03, -0.06)])
def test_measures_a_turned_rectangle(size, pose):
    found = find_rectangle(rim(pose, size), (1.0, 2.0, 0.0), size, (0.95, 1.05), reach=0.08)
    np.testing.assert_allclose(found, pose, atol=0.003)


def test_ignores_a_hook_that_sticks_out_and_other_heights():
    pose = (0.5, 0.5, math.radians(92))
    hook = rim((0.5, 0.5 + 0.32, 0.0), (0.04, 0.06))
    floor = rim((0.5, 0.5, 0.3), (0.9, 0.9), height=0.75)
    points = np.concatenate([rim(pose, BIN), hook, floor])
    found = find_rectangle(points, (0.5, 0.5, math.radians(90)), BIN, (0.95, 1.05), reach=0.08)
    np.testing.assert_allclose(found, pose, atol=0.003)


def test_finds_nothing():
    expected = (0.0, 0.0, 0.0)
    assert find_rectangle(np.empty((0, 3)), expected, BIN, (0.95, 1.05), reach=0.08) is None
    assert find_rectangle(rim(expected, (0.5, 0.3)), expected, BIN, (0.95, 1.05), reach=0.08) is None


def test_points_in_camera():
    matrix = np.array([[100.0, 0, 1], [0, 100.0, 1], [0, 0, 1]])
    depth = np.array([[2.0, 2.0, 2.0], [2.0, 2.0, np.inf], [2.0, 2.0, 0.0]])
    points = points_in_camera(depth, matrix)
    assert len(points) == 7
    np.testing.assert_allclose(points[0], (-0.02, -0.02, 2.0))
