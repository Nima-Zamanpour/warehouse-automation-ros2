"""Adds a second sorting arm to a line, on the other side of the belt, with boxes of its own."""

import copy

FOOT, SORTING_Y = (0.55, 2.7), 2.7  # from the foot of the bin arm, as in second_sorter.launch.py
TURNED = [0.0, 0.0, 0.0, 1.0]  # quaternion w, x, y, z: by 180 degrees around z


def second_arm(sorter: dict, name: str, prim_path: str, position: tuple) -> dict:
    """The same arm as ``sorter``. ``position`` is the foot of the bin arm."""
    robot = copy.deepcopy(sorter)
    robot |= {"name": name, "prim_path": prim_path, "orientation": list(TURNED)}
    robot["position"] = [position[0] + FOOT[0], position[1] + FOOT[1], 0.0]
    return robot


def second_boxes(usd_path: str, name: str, prim_path: str, position: tuple) -> dict:
    """The boxes of the first arm, turned around the middle of the bin."""
    place = [position[0], position[1] + 2 * SORTING_Y, 0.0]
    return {"name": name, "usd_path": usd_path, "prim_path": prim_path, "position": place, "orientation": list(TURNED)}
