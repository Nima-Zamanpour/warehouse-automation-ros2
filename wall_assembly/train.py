"""Learns to imitate the demonstrations. Needs PyTorch and onnx, but no simulator and no GPU.

This is behavior cloning with action chunks, as in ACT: from the two pictures, the network predicts the next 16 actions
at once instead of one. The motion gets smoother, and pauses in the demonstrations matter less.
"""

import argparse
import glob
import os
import time

import numpy as np
import torch
from torch import nn

HERE = os.path.dirname(os.path.abspath(__file__))
CHUNK = 16  # actions
MAX_STEP = torch.tensor([0.015, 0.010, 0.015])  # m, as in env.py. The network works with values from -1 to 1.
STATE_SCALE = torch.tensor([0.05, 0.01, 0.01, 0.01])


class Policy(nn.Module):
    def __init__(self, size, chunk: int = CHUNK):
        """size: how large the actions of the person typically are in each direction. Pushes are much larger than the
        small corrections sideways. Without this, the network would hardly learn the corrections."""
        super().__init__()
        self.register_buffer("size", size.repeat(chunk))
        layers, sizes = [], (3, 24, 48, 64, 64, 64)
        for channels_in, channels_out in zip(sizes, sizes[1:]):  # 128 pixels -> 4
            layers += [nn.Conv2d(channels_in, channels_out, 3, 2, 1), nn.BatchNorm2d(channels_out), nn.ReLU()]
        # Each camera has its own part, because it sees another direction of the error
        self.eyes = nn.ModuleList(nn.Sequential(*[_copy(layer) for layer in layers], nn.Flatten()) for _ in range(2))
        self.head = nn.Sequential(
            nn.Linear(2 * 64 * 4 * 4 + 4, 256), nn.ReLU(), nn.Dropout(0.1), nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, 3 * chunk),
        )  # fmt: skip

    def forward(self, above, side, state):
        return self.size * self.head(torch.cat([self.eyes[0](above), self.eyes[1](side), state], dim=1))


def _copy(layer: nn.Module) -> nn.Module:
    if isinstance(layer, nn.Conv2d):
        return nn.Conv2d(layer.in_channels, layer.out_channels, 3, 2, 1)
    return nn.BatchNorm2d(layer.num_features) if isinstance(layer, nn.BatchNorm2d) else nn.ReLU()


def load(paths, chunk: int = CHUNK):
    """All moments of all demonstrations: pictures, states, the next actions, and which of these exist.

    People move the mouse in bursts and rest in between. Moments without any movement are left out, because they would
    only teach the network to rest."""
    pictures, states, chunks, exists = [], [], [], []
    for path in paths:
        file = np.load(path)
        moves = np.abs(file["actions"]).max(axis=1) > 0.0002  # m
        actions = torch.from_numpy(file["actions"][moves]) / MAX_STEP
        count = len(actions)
        index = torch.arange(count)[:, None] + torch.arange(chunk)
        pictures.append(torch.from_numpy(file["pictures"][moves]))
        states.append(torch.from_numpy(file["states"][moves]) / STATE_SCALE)
        chunks.append(actions[index.clamp(max=count - 1)])
        exists.append(index < count)
    return [torch.cat(part) for part in (pictures, states, chunks, exists)]


def balance(chunks):
    """How often to show each moment. People wait in front of the hole while they line up the rod. If these moments were
    most of the data, the network would learn to wait, and never start to push."""
    pushes = (chunks[:, :, 1] > 0.1).any(dim=1)  # within the next actions
    share = pushes.float().mean().clamp(0.05, 0.95)
    return torch.where(pushes, 0.5 / share, 0.5 / (1 - share))


def error(policy, data, indices, augment: bool):
    pictures, states, chunks, exists = (part[indices] for part in data)
    x = pictures.permute(0, 1, 4, 2, 3).float() / 255
    if augment:  # other light, but never another place: this would make the action wrong
        x = x * torch.empty(len(x), 1, 3, 1, 1).uniform_(0.8, 1.2) + torch.empty(len(x), 1, 1, 1, 1).uniform_(-0.1, 0.1)
        x = (x + 0.02 * torch.randn_like(x)).clamp(0, 1)
        states = states + 0.02 * torch.randn_like(states)
    return distance(policy(x[:, 0], x[:, 1], states).view(chunks.shape), chunks, exists, policy.size[:3])


def distance(guess, chunks, exists, size):
    """The square makes the network answer with the average movement of the person. The absolute error, as in ACT, leads to
    the median, and this is 0 for somebody who moves only half of the time."""
    return (((guess - chunks) / size).square().mean(dim=2) * exists).sum() / exists.sum()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["rod", "nut"])
    parser.add_argument("--data", help="another folder in data/")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--output", help="another file than <task>_policy.onnx")
    parser.add_argument("--chunk", type=int, default=CHUNK, help="actions that the network predicts at once")
    arguments = parser.parse_args()
    torch.manual_seed(0)
    folder = arguments.data or {"rod": "demonstrations", "nut": "nut_demonstrations"}[arguments.task]
    paths = sorted(glob.glob(os.path.join(HERE, "data", folder, "*.npz")))
    held_back = paths[::10]  # every tenth demonstration only checks the result
    train = load([path for path in paths if path not in held_back], arguments.chunk)
    check = load(held_back, arguments.chunk)
    policy = Policy(train[2][:, 0].std(dim=0), arguments.chunk)
    print(f"{len(paths)} demonstrations, {len(train[0])} moments for the training", flush=True)
    optimizer = torch.optim.AdamW(policy.parameters(), lr=1e-3, weight_decay=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, 1e-3, total_steps=arguments.steps)
    weights = balance(train[2])
    print(f"error of a network that never moves: {distance(0, check[2], check[3], policy.size[:3]):.4f}", flush=True)
    start = time.time()
    for step in range(1, arguments.steps + 1):
        loss = error(policy, train, torch.multinomial(weights, 48, replacement=True), augment=True)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        if step % 250 == 0 or step == arguments.steps:
            policy.eval()
            with torch.no_grad():
                other = error(policy, check, torch.arange(len(check[0])), augment=False)
            policy.train()
            print(f"step {step}, {time.time() - start:.0f} s, error {loss:.4f}, on others {other:.4f}", flush=True)
    policy.eval()
    path = os.path.join(HERE, arguments.output or f"{arguments.task}_policy.onnx")
    torch.save(policy.state_dict(), os.path.splitext(path)[0] + ".pt")
    empty = torch.zeros(1, 3, 128, 128)
    names = ["above", "side", "state"]
    torch.onnx.export(
        policy, (empty, empty, torch.zeros(1, 4)), path, input_names=names, opset_version=12, dynamo=False
    )
    print(f"Saved {path}")
