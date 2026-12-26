"""Lets the trained policy of robot 1 (rod) or robot 2 (nut) work after parking errors that it has never seen. A nut only
counts if it can also be turned until it is tight at the wall.

--blind shows what happens without cameras: a program that trusts the parking position and pushes the part where the goal
should be.
"""

import argparse
import os
from multiprocessing import Pool

import cv2
import numpy as np
from env import MAX_STEP, TASKS, Task

HERE = os.path.dirname(os.path.abspath(__file__))
FIRST_SEED = {"rod": 1_000_000, "nut": 3_000_000}  # not used for demonstrations, or while something was changed
LIMIT = 200  # actions, 20 s
STATE_SCALE = np.array([0.05, 0.01, 0.01, 0.01], np.float32)


class Policy:
    """Looks again after ``repeat`` actions, although the network predicts more of them."""

    def __init__(self, path: str, repeat: int = 4):
        self.network, self.repeat = cv2.dnn.readNetFromONNX(path), repeat
        self.waiting = []

    def act(self, env: Task, on_look=None) -> np.ndarray:
        if not self.waiting:
            pictures, state = env.observe()
            for name, picture in zip(("above", "side"), pictures):
                self.network.setInput(picture.transpose(2, 0, 1)[None].astype(np.float32) / 255, name)
            self.network.setInput((state / STATE_SCALE)[None], "state")
            self.waiting = list(self.network.forward().reshape(-1, 3)[: self.repeat] * MAX_STEP)
            if on_look:
                on_look(pictures)
        return self.waiting.pop(0)


class Blind:
    def act(self, env: Task) -> np.ndarray:
        away = env.expected_goal - env.position
        return np.array([away[0], 0.006 if np.hypot(away[0], away[2]) < 0.0012 else 0.0, away[2]])


def run(job):
    task, seed, path, repeat, blind = job
    cv2.setNumThreads(1)
    env = TASKS[task](seed)
    env.reset()
    error = env.real_goal - env.expected_goal
    controller = Blind() if blind else Policy(path, repeat)
    for number in range(LIMIT):
        if env.step(controller.act(env)):
            good = task == "rod" or env.world.run(env.screw_on())[0]
            return number + 1 if good else None, np.hypot(error[0], error[2])
    return None, np.hypot(error[0], error[2])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=TASKS)
    parser.add_argument("--policy", help="another file than <task>_policy.onnx")
    parser.add_argument("--tries", type=int, default=100)
    parser.add_argument("--repeat", type=int, default=4)
    parser.add_argument("--blind", action="store_true")
    parser.add_argument("--seed", type=int, help="use others while you change something")
    a = parser.parse_args()
    with Pool(8) as pool:
        path = os.path.join(HERE, a.policy or f"{a.task}_policy.onnx")
        first = FIRST_SEED[a.task] if a.seed is None else a.seed
        jobs = [(a.task, first + i, path, a.repeat, a.blind) for i in range(a.tries)]
        results = pool.map(run, jobs, chunksize=2)
    times = [actions / 10 for actions, _ in results if actions]
    print(f"{a.task}, {'without cameras' if a.blind else 'policy'}: {len(times)} of {a.tries} worked", end="")
    print(f", {np.mean(times):.1f} s on average" if times else "")
    errors = np.array([error for _, error in results]) * 1000
    print(
        f"The goal was {np.mean(errors):.0f} mm away from its expected place on average, at most {max(errors):.0f} mm"
    )
