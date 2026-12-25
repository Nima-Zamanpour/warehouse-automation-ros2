"""Removes robots from a lidar scan. Knows nothing about ROS."""

import numpy as np

RADIUS = 0.9  # m, of a robot with a shelf (0.62), and what it drives until its position arrives


def hide(ranges: np.ndarray, angles: np.ndarray, lidar: np.ndarray, robots: list) -> np.ndarray:
    """The scan without the points that are close to a robot. ``lidar`` is x, y and yaw of the lidar in the map."""
    ranges = np.array(ranges, dtype=float)
    finite = np.flatnonzero(np.isfinite(ranges))
    directions = lidar[2] + angles[finite]
    points = lidar[:2] + ranges[finite, None] * np.stack([np.cos(directions), np.sin(directions)], axis=1)
    for robot in robots:
        close = np.linalg.norm(points - robot, axis=1) < RADIUS
        ranges[finite[close]] = 0.0  # nothing is known in this direction. inf would mean that it is free.
    return ranges
