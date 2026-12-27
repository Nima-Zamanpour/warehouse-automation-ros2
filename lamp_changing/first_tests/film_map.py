"""Films how the map grows: the map, the lamps on it, the way of the robot.   film_map.py SEED FILE.gif"""

import os
import signal
import subprocess
import sys
import time

import cv2
import numpy as np
import rclpy
from PIL import Image
from test_map import HERE, SCALE, Watch

LEFT, BOTTOM, WIDTH, HEIGHT = -1.0, -1.0, 22.0, 18.0  # m, the part of the map in the picture
EVERY = 1.5  # s between two pictures


def frame(w):
    """the picture of the map in a frame that stays the same while the map grows"""
    i, image = w.map.info, w.picture()
    x = round((i.origin.position.x - LEFT) * SCALE)
    y = round((HEIGHT + BOTTOM - i.origin.position.y) * SCALE) - len(image)
    move = np.float32([[1, 0, x], [0, 1, y]])
    out = cv2.warpAffine(image, move, (round(WIDTH * SCALE), round(HEIGHT * SCALE)), borderValue=(215, 215, 215))
    out = cv2.resize(out, None, fx=0.8, fy=0.8, interpolation=cv2.INTER_AREA)
    text = f"{w.now - w.first:3.0f} s    lamps found: {len(w.lamps()[0])}"
    cv2.putText(out, text, (16, len(out) - 10), 0, 0.6, (60, 50, 40), 1, cv2.LINE_AA)
    return Image.fromarray(out[..., ::-1]).quantize(32, dither=Image.Dither.NONE)


if __name__ == "__main__":
    seed, file = sys.argv[1:]
    command = ["ros2", "launch", str(HERE / "launch/map.launch.py"), f"seed:={seed}", "park:=false"]
    job = subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    rclpy.init()
    watch, start, last, frames = Watch(), time.time(), -9.0, []
    while time.time() - start < 400 and not watch.done:
        rclpy.spin_once(watch, timeout_sec=0.1)
        if watch.map and watch.path and watch.now - last > EVERY:
            last = watch.now
            frames.append(frame(watch))
    frames.append(frame(watch))
    times = [100] * (len(frames) - 1) + [3000]
    frames[0].save(file, save_all=True, append_images=frames[1:], duration=times, loop=0, optimize=True)
    print(len(frames), "pictures")
    os.killpg(job.pid, signal.SIGKILL)
