"""Records a video of the whole job: both robots drive along the wall, robot 1 inserts rods and robot 2 screws on nuts."""

import argparse
import os

import cv2
import mujoco
import numpy as np
from evaluate import HERE
from PIL import Image
from robot import STEP
from team import Team

VIEW, EYE = (880, 720), 240  # pixels
FPS, SPEED = 25, 2  # pictures per second, and how much faster than in reality
GIF_STEP = 8
GRAY = (40, 40, 40)
COLORS = {"rod": (190, 130, 0), "nut": (40, 130, 80)}


class Recorder:
    def __init__(self, team: Team, path: str):
        self.team, self.path = team, path
        self.renderer = mujoco.Renderer(team.world.model, VIEW[1], VIEW[0])
        self.camera = mujoco.MjvCamera()
        self.camera.azimuth, self.camera.elevation = 60, -20
        self.eyes = {team.rods: np.zeros((EYE, 2 * EYE, 3), np.uint8), team.nuts: np.zeros((EYE, 2 * EYE, 3), np.uint8)}
        self.video = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (VIEW[0] + 2 * EYE, VIEW[1]))
        self.gif, self.time, self.frames = [], 0.0, 0
        team.on_look, team.world.on_step = self.on_look, self.on_step

    def on_look(self, task, pictures) -> None:
        self.eyes[task] = np.hstack([cv2.resize(picture, (EYE, EYE)) for picture in pictures])

    def on_step(self) -> None:
        self.time += STEP
        if self.frames >= self.time * FPS / SPEED:
            return
        self.frames += 1
        team = self.team
        first, second = team.rods.robot.base[0], team.nuts.robot.base[0]
        self.camera.lookat[:] = [(first + second) / 2, -0.38, 0.66]
        self.camera.distance = 2.0 + 0.9 * (first - second)  # both robots stay in the picture
        self.renderer.update_scene(team.world.data, self.camera)
        image = self.renderer.render().copy()
        _write(image, f"{SPEED}x speed", (20, VIEW[1] - 20), 0.6)
        panels = [self._panel(team.rods, "Robot 1", "rods in the wall", team.inserted)]
        panels.append(self._panel(team.nuts, "Robot 2", "nuts tight", team.tight))
        frame = np.hstack([image, np.vstack(panels)])
        self.video.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        if self.frames % GIF_STEP == 0:
            self.gif.append(Image.fromarray(cv2.resize(frame, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA)))

    def _panel(self, task, name: str, what: str, results: dict) -> np.ndarray:
        doing = self.team.doing[task]
        learned = doing.startswith("network")
        head = np.full((VIEW[1] // 2 - EYE, 2 * EYE, 3), 240, np.uint8)
        _write(head, name, (14, 32), 0.8, COLORS[task.kind])
        _write(head, f"{sum(results.values())} of {self.team.holes} {what}", (170, 32), 0.65)
        _write(head, doing, (14, 66), 0.7, (200, 60, 20) if learned else GRAY)
        _write(head, "its cameras: from above, from the left", (14, 104), 0.5)
        # The pictures are dark while the network is not in control
        return np.vstack([head, self.eyes[task] if learned else self.eyes[task] // 3])

    def close(self) -> None:
        """The .gif runs twice as fast as the video."""
        self.video.release()
        some = Image.fromarray(np.vstack([np.asarray(picture) for picture in self.gif[:: len(self.gif) // 6]]))
        halves = [some.quantize(128, method) for method in (Image.Quantize.MEDIANCUT, Image.Quantize.MAXCOVERAGE)]
        colors = Image.new("P", (1, 1))
        colors.putpalette([value for half in halves for value in half.getpalette()[: 3 * 128]])
        first, *rest = (picture.quantize(palette=colors, dither=Image.Dither.NONE) for picture in self.gif)
        first.save(
            self.path.replace(".mp4", ".gif"),
            save_all=True,
            append_images=rest,
            duration=1000 * GIF_STEP // FPS // 2,
            loop=0,
        )


def _write(image, text: str, place, size: float, color=GRAY) -> None:
    cv2.putText(image, text, place, cv2.FONT_HERSHEY_SIMPLEX, size, color, 2 if size > 0.55 else 1, cv2.LINE_AA)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("output", help="an .mp4 file. A smaller .gif is saved next to it")
    parser.add_argument("--rod-policy", default="rod_policy.onnx")
    parser.add_argument("--nut-policy", default="nut_policy.onnx")
    parser.add_argument("--holes", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1_000_500)
    a = parser.parse_args()
    team = Team(a.holes, a.seed, os.path.join(HERE, a.rod_policy), os.path.join(HERE, a.nut_policy))
    recorder = Recorder(team, a.output)
    team.work()
    team.world.run(team.rods.robot.wait(1.0))
    recorder.close()
    for hole in range(a.holes):  # every hole counts, also if something did not work
        nut = "nut tight" if team.tight[hole] else "nut not tight"
        print(f"hole {hole}: {'rod in the wall' if team.inserted[hole] else 'rod not in the wall'}, {nut}")
