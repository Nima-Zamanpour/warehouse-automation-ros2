"""Draws concept.png: every step of the job in one picture. The arms are only posed."""

import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from husky import STOWED  # noqa: E402
from lidar import find_lamp, scan  # noqa: E402
from scene import HANG, SOCKET, Wind, build  # noqa: E402

W, H = 800, 560
WORK = {
    "left_": [-0.321, -1.509, 1.379, -3.011, -2.123, -3.142],
    "right_": [0.109, -0.665, 0.878, 1.357, -1.571, 1.461],
}
OPEN = {"left_": 0.27, "right_": 0.24}  # fingers on the neck and on the glass


def pose(m, names, arms, lights):
    d = mujoco.MjData(m)
    for side, q in arms.items():
        for n, x in zip(names, q):
            d.joint(side + n).qpos[0] = x
        for finger in ("right", "left"):
            for link, sign in (("driver", 1), ("spring_link", 1), ("follower", -1)):
                d.joint(f"{side}gripper_{finger}_{link}_joint").qpos[0] = sign * OPEN[side]
    for i in range(m.nlight):
        if "flash" in m.light(i).name:
            m.light_active[i] = lights
    mujoco.mj_forward(m, d)
    return d


def view(m, d, camera, w=W, h=H):
    r = mujoco.Renderer(m, h, w)
    if not isinstance(camera, str):
        look, distance, azimuth, elevation = camera
        camera = mujoco.MjvCamera()
        camera.lookat[:] = look
        camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
    r.update_scene(d, camera)
    image = r.render().copy()
    r.close()
    return image


def cloud(p, found, camera):
    look, distance, azimuth, elevation = camera
    a, e = np.radians(azimuth), np.radians(elevation)
    ahead = np.array([np.cos(e) * np.cos(a), np.cos(e) * np.sin(a), np.sin(e)])
    right = np.array([np.sin(a), -np.cos(a), 0])
    up, eye, k = np.cross(right, ahead), np.array(look) - ahead * distance, H / 2 / np.tan(np.radians(22.5))

    def pixel(x):
        z = (x - eye) @ ahead
        return W / 2 + k * ((x - eye) @ right) / z, H / 2 - k * ((x - eye) @ up) / z, z

    x, y, z = pixel(p)
    height = np.clip(p[:, 2] / 2.4 * 255, 0, 255).astype(np.uint8)
    color = cv2.applyColorMap(height, cv2.COLORMAP_TURBO)[:, 0, ::-1]
    image = np.full((H, W, 3), (22, 24, 34), np.uint8)
    for i in np.argsort(-z):
        if z[i] > 0.3 and 0 <= x[i] < W - 1 and 0 <= y[i] < H - 1:
            image[int(y[i]) : int(y[i]) + 2, int(x[i]) : int(x[i]) + 2] = color[i]
    x, y, z = pixel(found)
    cv2.circle(image, (int(x), int(y)), int(k * 0.25 / z) + 8, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(
        image, "lamp found", (int(x) - 60, int(y) - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255,) * 3, 2, cv2.LINE_AA
    )
    return image


def label(image, text):
    image[:44] = (image[:44] * 0.25).astype(np.uint8)
    cv2.putText(image, text, (14, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (255,) * 3, 2, cv2.LINE_AA)
    return image


if __name__ == "__main__":
    m, names = build([-0.3, -0.4], 0.95)
    d = pose(m, names, STOWED, False)
    wind, random, points = Wind(m, seed=3), np.random.default_rng(3), []
    wind.blow(d, 2)
    wind.blow(d, 2, lambda: points.append(scan(m, d, random)))
    turns = len(points)
    points, own = (np.concatenate(p) for p in zip(*points))
    found = np.array(find_lamp(points, own, d.site("lidar").xpos, turns)[0][1:])
    search = view(m, d, ([1.3, 1.7, 0.9], 6.6, 62, -16))
    seen = cloud(points, found, ([1.2, 2.0, 0.9], 7.5, 62, -22))

    at, lamp = [HANG[0] - 0.60, HANG[1]], HANG - [0, 0, SOCKET]
    whole, close = (lamp + [-0.40, 0, -0.60], 3.1, 125, -10), (lamp + [-0.02, 0, -0.03], 1.15, 128, -14)
    m, names = build(at, 0.0, held=True)
    d = pose(m, names, WORK, True)
    there = view(m, d, whole)
    eye = view(m, d, "right_camera", W // 2)
    d = pose(m, names, WORK, False)
    eye = np.hstack([view(m, d, "right_camera", W // 2), eye])
    m, names = build(at, 0.0, night=False, held=True)
    d = pose(m, names, WORK, False)
    panels = [
        (search, "1. Night, wind, lamp somewhere"),
        (seen, "2. Ouster OS1 lidar finds the lamp roughly"),
        (there, "3. Husky drives there, flashlights on"),
        (view(m, d, close), "4. One arm holds, one screws (by day to see it)"),
        (eye, "5. RealSense at the gripper: light off / on"),
        (view(m, d, whole), "Husky A200, 2x UR5e, 2x Robotiq 2F-85"),
    ]
    panels = [label(p.copy(), t) for p, t in panels]
    sheet = np.vstack([np.hstack(panels[i : i + 2]) for i in (0, 2, 4)])
    cv2.imwrite(str(HERE / "concept.png"), sheet[:, :, ::-1])
