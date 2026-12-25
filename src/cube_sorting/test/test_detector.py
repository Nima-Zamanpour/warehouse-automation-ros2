"""The detector on drawn pictures, with cubes at known places."""

import cv2
import numpy as np
import pytest
from cube_sorting.detector import CUBE, color_of_bin, find_cubes

HEIGHT, WIDTH, FOCAL_LENGTH = 480, 640, 960.0
MATRIX = np.array([[FOCAL_LENGTH, 0, 319.5], [0, FOCAL_LENGTH, 239.5], [0, 0, 1]])
FLOOR, TOP = 1.35, 1.30  # distances from the camera
RGB = {"blue": (13, 51, 217), "green": (13, 153, 38), "yellow": (242, 204, 13)}


def draw(cubes):
    """A picture of an orange bin with cubes: (colour, x, y, angle in degrees)."""
    color = np.full((HEIGHT, WIDTH, 3), (217, 64, 15), dtype=np.uint8)
    depth = np.full((HEIGHT, WIDTH), FLOOR, dtype=np.float32)
    for name, x, y, angle in cubes:
        centre = (319.5 + FOCAL_LENGTH * x / TOP, 239.5 + FOCAL_LENGTH * y / TOP)
        side = CUBE * FOCAL_LENGTH / TOP
        corners = cv2.boxPoints((centre, (side, side), angle)).round().astype(int)
        cv2.fillPoly(color, [corners], RGB[name])
        cv2.fillPoly(depth, [corners], TOP)
    return color, depth


def distance(cube, x, y):
    return np.hypot(cube.position[0] - x, cube.position[1] - y)


def test_empty_bin():
    assert find_cubes(*draw([]), MATRIX) == []


def test_one_cube_of_each_colour():
    places = {"blue": (-0.15, 0.05, 10), "green": (0.0, -0.1, 45), "yellow": (0.2, 0.08, 71)}
    cubes = find_cubes(*draw([(name, *place) for name, place in places.items()]), MATRIX)
    assert {cube.color for cube in cubes} == set(places)
    for cube in cubes:
        assert distance(cube, *places[cube.color][:2]) < 0.004
        assert cube.position[2] == pytest.approx(TOP, abs=0.001)


@pytest.mark.parametrize("angle", [0, 20, 45, 70])
def test_touching_cubes_are_not_gripped_at_their_seam(angle):
    along = np.array([np.cos(np.radians(angle)), np.sin(np.radians(angle))]) * CUBE
    places = [i * along for i in (-1, 0, 1)]
    cubes = find_cubes(*draw([("blue", *place, angle) for place in places]), MATRIX)
    assert len(cubes) == 1
    assert min(distance(cubes[0], *place) for place in places) < 0.007


def test_things_beside_the_bin_do_not_matter():
    color, depth = draw([("yellow", 0.1, 0.05, 30)])
    color[:50, 300:340], depth[:50, 300:340] = RGB["yellow"], 1.15  # a light barrier, higher than the cubes
    cubes = find_cubes(color, depth, MATRIX)
    assert len(cubes) == 1
    assert distance(cubes[0], 0.1, 0.05) < 0.004


def test_partly_hidden_cube_does_not_count_as_empty():
    color, depth = draw([("green", 0.0, 0.0, 0)])
    color[:, 320:] = (217, 64, 15)
    assert [cube.color for cube in find_cubes(color, depth, MATRIX)] == ["green"]


def test_color_of_a_bin():
    assert color_of_bin(*draw([]), MATRIX) == "none"
    assert color_of_bin(*draw([("yellow", 0.1, 0.05, 30)]), MATRIX) == "yellow"
    mixed = [("blue", -0.2, 0.0, 0), ("green", 0.0, 0.1, 15), ("green", 0.2, -0.1, 40)]
    assert color_of_bin(*draw(mixed), MATRIX) == "green"


def test_color_of_a_bin_ignores_things_beside_it():
    color, depth = draw([("blue", 0.1, 0.05, 30)])
    color[:50], depth[:50] = RGB["yellow"], 1.15
    assert color_of_bin(color, depth, MATRIX) == "blue"
