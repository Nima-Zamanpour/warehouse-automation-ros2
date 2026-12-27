"""Films the whole change in a garden, six times as fast as in reality.   film_change.py SEED FILE.mp4"""

import sys

import cv2
import mujoco
import numpy as np
from test_change import one

W, H, SPEED, RATE = 640, 480, 6, 15
# where to look (from the robot, in m), distance, azimuth from its front, elevation
VIEWS = ((0.25, 0, 1.0), 3.1, 145, -10), ((0.45, 0, 1.0), 1.5, -125, -12)


class Film:
    def __init__(self, file):
        self.film = cv2.VideoWriter(file, cv2.VideoWriter_fourcc(*"mp4v"), RATE, (2 * W, H))
        self.renderer, self.next, self.last = None, 0.0, None

    def __call__(self, w):
        m, d = w.true_m, w.true_d
        if d.time < self.next:
            return
        if self.renderer is None:
            for i in range(m.nlight):
                if "flash" in m.light(i).name:
                    m.light_active[i] = True
            self.renderer = mujoco.Renderer(m, H, W)
        self.next = d.time + SPEED / RATE
        images, front = [], np.degrees(np.arctan2(w.turn[1, 0], w.turn[0, 0]))
        for look, distance, azimuth, elevation in VIEWS:
            camera = mujoco.MjvCamera()
            camera.lookat[:] = w.at + w.turn @ look
            camera.distance, camera.azimuth, camera.elevation = distance, front + azimuth, elevation
            self.renderer.update_scene(d, camera)
            images.append(self.renderer.render().copy())
        self.last = (255 * (np.hstack(images)[:, :, ::-1] / 255) ** 0.6).astype(np.uint8)
        self.film.write(self.last)


if __name__ == "__main__":
    film = Film(sys.argv[2])
    print(one(int(sys.argv[1]), film))
    film.film.release()
    cv2.imwrite(sys.argv[2].replace(".mp4", ".png"), film.last)
