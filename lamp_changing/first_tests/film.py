"""Films one job of test_screw.py, four times as fast as in reality.   film.py in|out SEED FILE.mp4"""

import sys

import cv2
import mujoco
import numpy as np
from test_screw import job

W, H, SPEED, RATE = 640, 480, 4, 15
VIEWS = ([2.35, 3.4, 1.15], 2.6, 65, -8), ([2.6, 3.4, 1.38], 0.75, 100, 28)  # look at, distance, azimuth, elevation


def main(kind, seed, file):
    film, renderer, next_time = None, None, 0.0

    def record(w):
        nonlocal film, renderer, next_time
        if w.d.time < next_time:
            return
        if renderer is None:
            for i in range(w.m.nlight):
                if "flash" in w.m.light(i).name:
                    w.m.light_active[i] = True
            renderer = mujoco.Renderer(w.m, H, W)
            film = cv2.VideoWriter(file, cv2.VideoWriter_fourcc(*"mp4v"), RATE, (2 * W, H))
        next_time = w.d.time + SPEED / RATE
        images = []
        for look, distance, azimuth, elevation in VIEWS:
            camera = mujoco.MjvCamera()
            camera.lookat[:] = look
            camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
            renderer.update_scene(w.d, camera)
            images.append(renderer.render().copy())
        brighter = 255 * (np.hstack(images)[:, :, ::-1] / 255) ** 0.6
        film.write(brighter.astype(np.uint8))

    print(job((kind, seed), record))
    film.release()


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), sys.argv[3])
