"""Records demonstrations for robot 1 (rod) or robot 2 (nut). You move the part with the mouse, and every action is saved
with what the cameras saw.

Move the mouse: the part follows, left, right, up and down along the wall. Left button: push it towards the wall. Right
button: pull it back. Keys: x throws the current demonstration away, q stops. A demonstration is saved as soon as the rod
is in the hole, or the nut is on the end of the rod.
"""

import argparse
import glob
import os
import time

import cv2
import mujoco
import numpy as np
from env import MAX_STEP, PERIOD, TASKS, Task
from robot_model import CAMERAS
from scene import CLEARANCE, ROBOT_GROUP, ROD_GROUP, ROD_RADIUS

HERE = os.path.dirname(os.path.abspath(__file__))
FOLDERS = {"rod": "demonstrations", "nut": "nut_demonstrations"}  # in data/
VIEW = 440  # pixels, of each of the three pictures in the window
SCALE = 0.0003  # m that the rod moves for each pixel
PUSH, PULL = 0.006, -0.010  # m for each action
TOO_LONG = 40  # s
RED, DARK, LIGHT = (30, 30, 210), (30, 30, 30), (235, 235, 235)  # blue, green, red


class Demonstration:
    def __init__(self):
        self.pictures, self.states, self.actions = [], [], []

    def add(self, pictures, state, action) -> None:
        if self.actions or np.abs(action).max() > 0.0005:  # leave out the time before the first movement
            self.pictures.append(pictures)
            self.states.append(state)
            self.actions.append(np.asarray(action, np.float32))

    def save(self, folder: str, number: int | None = None) -> str:
        os.makedirs(folder, exist_ok=True)
        if number is None:
            numbers = [int(os.path.basename(path)[:-4]) for path in glob.glob(os.path.join(folder, "*.npz"))]
            number = max(numbers, default=-1) + 1
        path = os.path.join(folder, f"{number:05d}.npz")
        np.savez_compressed(path, pictures=self.pictures, states=self.states, actions=self.actions)
        return path


class Window:
    def __init__(self, env: Task):
        self.env, self.is_nut = env, env.kind == "nut"
        self.name = "Put the nut onto the rod" if self.is_nut else "Push the rod into the hole"
        self.goal = "rod" if self.is_nut else "wall"  # what the part meets first
        self.circle = ROD_RADIUS + CLEARANCE if self.is_nut else ROD_RADIUS
        self.renderer = mujoco.Renderer(env.model, VIEW, VIEW)
        self.camera = mujoco.MjvCamera()
        self.camera.distance, self.camera.azimuth, self.camera.elevation = 0.13, 90, 0  # straight at the wall
        self.only_wall = mujoco.MjvOption()
        self.only_wall.geomgroup[ROBOT_GROUP] = 0
        self.only_wall.geomgroup[ROD_GROUP] = self.is_nut
        self.only_wall.sitegroup[:] = 0
        self.mouse, self.left, self.right, self.key = np.zeros(2), False, False, -1
        self.eyes = [np.zeros((VIEW, VIEW, 3), np.uint8)] * 2
        cv2.namedWindow(self.name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.name, self._on_mouse)

    def _on_mouse(self, event, x, y, flags, _) -> None:
        self.mouse = np.array([x, y], float)
        self.left = bool(flags & cv2.EVENT_FLAG_LBUTTON) and event != cv2.EVENT_LBUTTONUP
        self.right = bool(flags & cv2.EVENT_FLAG_RBUTTON) and event != cv2.EVENT_RBUTTONUP

    def draw(self, text: str, pictures=None) -> np.ndarray:
        """Left: the wall without the robot. The others: what the network will see, only larger. The crosshair shows where
        the part arrives if it is pushed now. It is only in the window, not in the saved pictures."""
        env = self.env
        if pictures is not None:
            self.eyes = [cv2.resize(p, (VIEW, VIEW), interpolation=cv2.INTER_CUBIC)[:, :, ::-1] for p in pictures]
        goal = env.goal()
        self.camera.lookat[:] = goal
        self.renderer.update_scene(env.data, self.camera, self.only_wall)
        views = [np.ascontiguousarray(view) for view in (self.renderer.render()[:, :, ::-1], *self.eyes)]

        front, yaw = env.front(), env.robot.base[2]
        push, deep = np.array([-np.sin(yaw), np.cos(yaw), 0]), front[1] - goal[1]
        aim = front - push * deep / push[1]
        eye = self.camera.lookat - [0, self.camera.distance, 0]
        x, y, scale = _pixel(aim, eye, np.array([[1.0, 0, 0], [0, 0, 1], [0, -1, 0]]).T, env.model.vis.global_.fovy)
        _crosshair(views[0], x, y, self.circle * scale)
        for view, name in zip(views[1:], CAMERAS):
            name = env.robot.name + name
            camera = env.data.camera(name)
            x, y, _ = _pixel(aim, camera.xpos, camera.xmat.reshape(3, 3), env.model.camera(name).fovy[0])
            if deep < 0.002:  # before the part is where it should be
                _crosshair(view, x, y)

        touches = env.touches()
        if touches:
            contact = f"touches the {self.goal}"
        else:
            contact = (
                f"{1000 * abs(deep):.0f} mm {'to' if deep < 0 else 'over' if self.is_nut else 'in'} the {self.goal}"
            )
        names = (
            f"Aim: put the circle on the {'rod' if self.is_nut else 'hole'}",
            "From above: left and right",
            "From the left: up and down",
        )
        for view, name in zip(views, names):
            cv2.putText(view, name, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, DARK, 1, cv2.LINE_AA)
            view[:, -2:] = LIGHT
        color = RED if touches else DARK
        cv2.putText(views[0], contact, (12, VIEW - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2, cv2.LINE_AA)
        bar = np.full((32, 3 * VIEW, 3), 235, np.uint8)
        keys = "move: mouse   push in: left button   pull back: right button   x: again   q: stop"
        for x, words in ((12, text), (VIEW + 12, keys)):
            cv2.putText(bar, words, (x, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.55, DARK, 1, cv2.LINE_AA)
        return np.vstack([np.hstack(views), bar])

    def show(self, text: str, pictures=None) -> None:
        cv2.imshow(self.name, self.draw(text, pictures))
        key = cv2.waitKey(1) & 0xFF
        if key != 255:
            self.key = key

    def is_closed(self) -> bool:
        return self.key == ord("q") or cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE) < 1


def _pixel(point, eye, axes, fovy: float) -> tuple[float, float, float]:
    """Where a camera sees a point, and how many pixels a metre has there. Axes: right, up and back in the columns."""
    right, up, back = (np.asarray(point) - eye) @ axes
    scale = VIEW / 2 / np.tan(np.radians(fovy) / 2) / -back
    return VIEW / 2 + right * scale, VIEW / 2 - up * scale, scale


def _crosshair(view: np.ndarray, x: float, y: float, radius: float = 0) -> None:
    x, y, radius = round(x), round(y), round(radius)
    long, gap = max(22, radius + 16), 5
    for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        cv2.line(view, (x + gap * dx, y + gap * dy), (x + long * dx, y + long * dy), RED, 2, cv2.LINE_AA)
    cv2.circle(view, (x, y), 1, RED, 2, cv2.LINE_AA)
    if radius:  # as large as the rod
        cv2.circle(view, (x, y), radius, RED, 2, cv2.LINE_AA)


def record_one(env: Task, window: Window, saved: int):
    """One demonstration by a person, or None if it was thrown away"""
    env.reset()
    window.key = -1
    pictures, state = env.observe()
    while not window.left:
        window.show(f"{saved} saved. Click to start.", pictures)
        if window.is_closed():
            return None
        time.sleep(0.02)
    start_mouse, start = window.mouse.copy(), env.target.copy()
    demonstration = Demonstration()
    clock = time.monotonic()
    for number in range(round(TOO_LONG / PERIOD)):
        pictures, state = env.observe()
        right, down = (window.mouse - start_mouse) * SCALE
        forward = PUSH if window.left and number > 3 else PULL if window.right else 0.0
        way = start + [right, 0, -down] - env.target
        action = np.clip([way[0], forward, way[2]], -MAX_STEP, MAX_STEP)
        demonstration.add(pictures, state, action)
        done = env.step(action)
        window.show(f"{saved} saved. {number * PERIOD:.0f} s", pictures)
        if done:
            return demonstration
        if window.is_closed() or window.key == ord("x") or env.is_lost():
            return None
        clock += PERIOD
        time.sleep(max(0.0, clock - time.monotonic()))
        clock = max(clock, time.monotonic() - PERIOD)
    return None


def practice_one(env: Task):
    """One demonstration by a program that knows where the goal is. Only to test the training."""
    env.reset()
    demonstration, rng = Demonstration(), env.rng
    speed, noise = rng.uniform(0.25, 0.5), np.zeros(3)
    for _ in range(150):
        pictures, state = env.observe()
        away = env.real_goal - env.robot.from_base(env.front())
        beside = np.hypot(away[0], away[2])
        inside = away[1] < -0.003 and beside < 0.005
        forward = 0.006 if beside < env.tolerance or inside else 0.004 if away[1] > 0.015 else 0.0
        action = np.clip([away[0] * speed, forward, away[2] * speed], -MAX_STEP, MAX_STEP)
        demonstration.add(pictures, state, action)
        # The arm does something slightly different, so the demonstrations also show how to correct mistakes
        noise = 0.8 * noise + rng.normal(0, 0.0006, 3) * [1, 0, 1] * (not inside)
        if env.step(action + noise):
            return demonstration
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "task", choices=TASKS, help="rod: robot 1 puts it into the hole, nut: robot 2 puts it onto the rod"
    )
    parser.add_argument(
        "--practice", type=int, help="let a program make this many demonstrations, to test the training"
    )
    parser.add_argument("--seed", type=int, default=None)
    arguments = parser.parse_args()
    env = TASKS[arguments.task](int(time.time()) if arguments.seed is None else arguments.seed)
    if arguments.practice:
        folder = os.path.join(HERE, "data", f"{arguments.task}_practice")
        made = [demonstration for _ in range(arguments.practice) if (demonstration := practice_one(env))]
        for i, demonstration in enumerate(made):
            demonstration.save(folder, 1000 * (arguments.seed or 0) + i)
        print(f"{len(made)} of {arguments.practice}, {np.mean([len(d.actions) for d in made]):.0f} actions each")
    else:
        folder = os.path.join(HERE, "data", FOLDERS[arguments.task])
        window = Window(env)
        saved = len(glob.glob(os.path.join(folder, "*.npz")))
        while not window.is_closed():
            demonstration = record_one(env, window, saved)
            if demonstration:
                print("Saved", demonstration.save(folder), f"({len(demonstration.actions) * PERIOD:.0f} s)")
                saved += 1
        print(f"{saved} demonstrations in {folder}")
