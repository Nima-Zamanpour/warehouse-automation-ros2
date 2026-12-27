"""What the robot can do: plan a free way, catch the swinging lamp, screw a bulb in and out.

The skills only use what a real robot would know: pictures (Eyes), joint angles, the width of the gripper and the force
sensor. They check themselves and say what went wrong."""

import copy

import mujoco
import numpy as np
from bulb import DEPTH, GLASS_AT, PITCH
from husky import PADS, STOWED
from robot import FORCE_SPEED, SOFTNESS, SPRING, STEP, TURN_SPEED, frame, smooth
from scene import CABLE, NECK, SOCKET

CLEAR = 0.005, 0.015  # m, free space around the arms: at both ends of a way, and between them
# m, how far in front of the lamp the left arm waits and how far to the side it can follow it, the best ones first
WAIT_AND_REACH = (0.24, 0.13), (0.20, 0.13), (0.24, 0.09), (0.20, 0.09), (0.16, 0.09), (0.20, 0.06), (0.16, 0.06)
PUSH, FEEL, PULL = 5.0, 4.0, 10.0  # N: while screwing, to touch, to test whether the bulb holds
TIGHT = 1.0  # Nm
STOP = "too much force", "lamp lost"
TOO_MUCH = 60.0  # N, the arm stops at once
DEEPER = 0.008  # m, so much deeper than the middle of the pads the neck should be when the fingers close
HELD = 0.12, 0.312  # how closed the fingers are around the neck. More closed: only the tips hold it, and it slips out
TOUCH = 35.0  # N, more than the gripper weighs: something is in the way


class Planner:
    """Finds joint angles and ways on which nothing touches. It has its own model of the surroundings, in which the lamp
    is where the robot has seen it. `lamp` is the direction in which it hangs."""

    def __init__(self, world):
        self.w, self.m = world, copy.copy(world.m)
        self.margin, self.ends = self.m.geom_margin.copy(), []
        self.d = mujoco.MjData(self.m)
        self.random, self.bulb_at = np.random.default_rng(0), []  # "hand" and "lamp" are possible
        self.at_rack = False  # may the gripper touch the rack and the box?
        self.lamp, self.hook, self.swings = np.array([0, 0, -1.0]), world.hang, []
        self.bulb = world.m.joint("bulb").qposadr[0]
        parts = [f"{f}_{k}_joint" for f in ("right", "left") for k in ("driver", "spring_link", "follower")]
        self.fingers = [world.m.joint("right_gripper_" + p).qposadr[0] for p in parts]
        d, tool = self.d, world.m.body("right_tool0").id
        mujoco.mj_kinematics(self.m, d)  # how far the palm is from a bulb that the fingers hold in the middle
        d.qpos[world.m.joint("bulb").qposadr[0] :][:7] = 0
        d.geom_xpos[world.m.geom("bulb_glass").id] = d.xpos[tool] + d.xmat[tool].reshape(3, 3) @ [0, 0, PADS]
        palm = [g for g in range(self.m.ngeom) if world.pair[g] == "right_gripper_base" and self.m.geom_contype[g]]
        self.gap = min(mujoco.mj_geomDistance(self.m, d, world.m.geom("bulb_glass").id, g, 0.1, None) for g in palm)

    def free(self, side, angles, near_lamp=False):
        """does nothing touch the arm? With near_lamp, the gripper may touch the lamp.

        With `bulb_at` both in the hand and in the lamp, the way must be free with an empty hand and on the way back"""
        return all(self._free(side, angles, near_lamp, bulb) for bulb in self.bulb_at or [None])

    def _free(self, side, angles, near_lamp, bulb):
        w, d = self.w, self.d
        at_end = not self.ends or any(abs(angles - e).max() < 0.15 for e in self.ends)
        at_end &= not (near_lamp and side == "left_")  # a swinging lamp needs more space beside the forearm
        self.m.geom_margin[:] = self.margin + CLEAR[0 if at_end else 1] / 2  # both geoms have a margin
        if bulb == "hand" and not near_lamp:  # a light touch is enough to turn the bulb in the fingers
            self.m.geom_margin[w.is_bulb] += 0.015
        d.qpos[:] = w.d.qpos
        swing = np.array([1 - self.lamp[2], self.lamp[1], -self.lamp[0], 0])  # turns "down" into this direction
        d.qpos[self.m.joint("swing").qposadr[0] :][:4] = swing / np.linalg.norm(swing)
        d.qpos[w.arms[side].qpos] = angles
        d.qpos[self.bulb : self.bulb + 7] = [0, 0, -2, 1, 0, 0, 0]
        if bulb:  # closed around a bulb, the fingers reach further, and open ones are wider
            d.qpos[self.fingers] = [0.27, 0.27, -0.27] * 2 if bulb == "hand" else 0
        mujoco.mj_kinematics(self.m, d)
        if bulb:
            body = self.m.body("right_tool0" if bulb == "hand" else "socket").id
            along = PADS - GLASS_AT if bulb == "hand" else DEPTH
            place = d.xpos[body] + d.xmat[body].reshape(3, 3) @ [0, 0, along]
            d.qpos[self.bulb : self.bulb + 7] = [*place, *d.xquat[body]]
            mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_collision(self.m, d)
        for c in d.contact[: d.ncon]:
            a, b = w.pair[c.geom1], w.pair[c.geom2]
            if bulb == "lamp":  # there it counts as a part of the lamp
                a, b = ("lamp" if x in ("bulb", "socket") else x for x in (a, b))
            elif bulb and "bulb" in (a, b):  # it counts as a part of the right arm, but may touch the fingers
                if "socket" in (a, b) or w.wanted[c.geom1] and w.wanted[c.geom2]:
                    continue  # it belongs there
                a, b = ("right_gripper_bulb" if x == "bulb" else x for x in (a, b))
            mine = a.startswith(side), b.startswith(side)
            tools = "gripper" in a and "gripper" in b and all(mine)
            tools |= near_lamp and "lamp" in (a, b) and ("gripper" in a or "gripper" in b)
            tools |= self.at_rack and ("gripper" in a or "gripper" in b) and ("rack" in (a, b) or "box" in (a, b))
            if any(mine) and not tools:
                return False
        return True

    def apart(self, side, angles, room=0.01):
        """is the arm away from the robot itself and the other arm? Fast enough to ask while it moves"""
        w, d = self.w, self.d
        self.m.geom_margin[:] = self.margin + room / 2
        d.qpos[:] = w.d.qpos
        d.qpos[w.arms[side].qpos] = angles
        d.qpos[self.bulb : self.bulb + 7] = [0, 0, -2, 1, 0, 0, 0]
        mujoco.mj_kinematics(self.m, d)
        mujoco.mj_comPos(self.m, d)
        mujoco.mj_collision(self.m, d)
        for c in d.contact[: d.ncon]:
            names = w.pair[c.geom1], w.pair[c.geom2]
            mine = [n.startswith(side) for n in names]
            if (
                any(mine)
                and not {"lamp", "socket", "bulb"} & set(names)
                and not all(side + "gripper" in n for n in names)
            ):
                return False
        return True

    def way_is_free(self, side, start, goal):
        """first a few places, then every 0.015 rad (at most 1.5 cm at the hand), so that nothing thin is missed"""
        for step in (0.12, 0.015):
            n = int(np.ceil(abs(goal - start).max() / step)) + 1
            for t in np.linspace(0, 1, n):
                if not self.free_from_swings(side, start + t * (goal - start)):
                    return False
        return True

    def free_from_swings(self, side, angles):
        """is it free wherever the lamp swings to? `swings` are places of its neck"""
        now = self.lamp, self.m.body("lamp").pos.copy()
        try:
            for neck in self.swings:
                self.put_lamp(neck)
                if not self.free(side, angles):
                    return False
        finally:
            self.lamp, self.m.body("lamp").pos[:] = now
        return bool(self.swings) or self.free(side, angles)

    def put_lamp(self, neck):
        way = neck - self.hook
        self.lamp = way / np.linalg.norm(way)
        self.m.body("lamp").pos[:] = neck - NECK * self.lamp

    def way(self, side, goal, tries=400):
        """joint angles to pass on the way to a goal, or None. Two trees grow towards each other (RRT-Connect)"""
        start = self.w.arms[side].angles.copy()
        self.ends = [start, goal]
        way = self._way(side, start, goal, tries)
        self.ends = []
        return way

    def _way(self, side, start, goal, tries):
        if self.way_is_free(side, start, goal):
            return [goal]
        low, high = np.minimum(start, goal) - 1.2, np.maximum(start, goal) + 1.2
        trees = [([start], [None]), ([goal], [None])]
        for k in range(tries):
            here, there = trees[k % 2], trees[1 - k % 2]
            new = self._grow(side, here, self.random.uniform(low, high), 1)
            if new is not None and np.array_equal(self._grow(side, there, new, 20), new):
                ways = []
                for points, parents in trees:
                    i = next(i for i, p in enumerate(points) if np.array_equal(p, new))
                    way = []
                    while i is not None:
                        way.append(points[i])
                        i = parents[i]
                    ways.append(way)
                return self._shorten(side, ways[0][::-1] + ways[1][1:])
        return None

    def _grow(self, side, tree, goal, steps):
        points, parents = tree
        i = int(np.argmin([abs(p - goal).max() for p in points]))
        new = None
        for _ in range(steps):
            way = goal - points[i]
            size = abs(way).max()
            step = goal.copy() if size <= 0.4 else points[i] + way * 0.4 / size
            if not self.way_is_free(side, points[i], step):
                return new
            points.append(step), parents.append(i)
            i, new = len(points) - 1, step
            if size <= 0.4:
                break
        return new

    def _shorten(self, side, way):
        for _ in range(40):
            if len(way) < 3:
                break
            i, j = sorted(self.random.choice(len(way), 2, replace=False))
            if j > i + 1 and self.way_is_free(side, way[i], way[j]):
                way = way[: i + 1] + way[j:]
        return way[1:]

    def reach(self, side, poses, check=lambda q: True, tries=25, last=None, search=400):
        """The shortest way to one of some poses. `last` sets the last joint, if its turn does not matter. Then the first
        way is good enough"""
        arm, best = self.w.arms[side], None
        for place, turn in poses:
            found = []
            for _ in range(tries):
                q = arm.solve(place, turn, arm.angles + self.random.normal(0, 1.0, 6))
                if q is not None and last is not None:
                    q[5] = last
                if q is not None and abs(q).max() < 6.2 and not any(abs(q - f).max() < 0.05 for f in found):
                    found.append(q)
            for q in sorted(found, key=lambda q: abs(q - arm.angles).max())[:6]:
                if best and abs(q - arm.angles).max() > best[0]:
                    break
                if self.free(side, q) and check(q):
                    way = self.way(side, q, search)
                    if way and last is not None:
                        return way
                    if way:
                        best = abs(q - arm.angles).max(), way
                        break
        return best[1] if best else None


class Pendulum:
    """Predicts where the neck of the lamp will be. A Kalman filter for a pendulum that the wind pushes."""

    def __init__(self, hook):
        self.speed = np.sqrt(9.81 / (NECK + 0.03))
        rest = np.array(hook) - [0, 0, NECK]
        self.x = np.stack([rest, np.zeros(3), rest])  # place, velocity, middle; one column for x, y and z
        self.p = np.diag([0.1, 0.3, 0.05]) ** 2
        self.t = None

    def _step(self, dt):
        w, c, s = self.speed, np.cos(self.speed * dt), np.sin(self.speed * dt)
        return np.array([[c, s / w, 1 - c], [-w * s, c, w * s], [0, 0, 1]])

    def see(self, t, place):
        if self.t is not None and t <= self.t:
            return
        if self.t is not None:
            a, dt = self._step(t - self.t), t - self.t
            self.x = a @ self.x
            self.p = a @ self.p @ a.T + np.diag([0, 0.5 * dt, 0.05 * dt]) ** 2 / max(dt, 1e-3)
        self.t = t
        k = self.p[:, 0] / (self.p[0, 0] + 0.004**2)
        self.x += np.outer(k, place - self.x[0])
        self.p -= np.outer(k, self.p[0])

    def at(self, t):
        x = self._step(t - self.t) @ self.x
        return x[0], x[1]


class Job:
    def __init__(self, world):
        self.w, self.plan = world, Planner(world)
        self.hook = world.hang + world.random.normal(0, 0.006, 3)  # seen by the lidar from close up
        self.lamp = Pendulum(self.hook)
        self.plan.hook = self.hook
        self.notes, self.seen, self.bad = [], [], []
        self.clock, self.caught, self.reached_by = 0, False, []
        self.tell = lambda text: None  # gets every note at once

    def note(self, text):
        self.notes.append(f"{self.w.d.time:.1f} s: {text}")
        self.tell(text)

    # The left arm

    def watch(self, seconds):
        for _ in range(round(seconds / STEP)):
            t, place = self._new_picture()
            self.lamp.see(t, place)
            self.seen.append(place)
            yield

    def _new_picture(self):
        """a new one comes only 30 times per second"""
        if self.w.d.time >= self.clock:
            self.clock = self.w.d.time + 1 / 30
            self.picture = self.w.eyes.neck()
        return self.picture

    def see_lamp(self, neck):
        """tells the planner where the lamp is"""
        self.plan.put_lamp(neck)

    def catch(self, tries=5):
        """the left gripper follows the lamp, comes closer and closes around its neck"""
        arm = self.w.left
        yield from arm.grip(False)
        for _ in range(4):
            way = self._way_to_lamp(arm)
            if way:
                break
            self.note("no free way to the lamp, watching it longer")
            yield from self.watch(3)
        else:
            return "no way to the lamp"
        self.reached_by = [arm.angles.copy(), *way]
        for q in way:
            yield from _both(arm.move_joints(q), self.watch(30))
        self.held_from = arm.angles.copy()
        self.home, turn, _ = arm.pose()
        self.tilted = turn
        self.home = self.home + self.away * turn[:, 2]
        for _ in range(tries):
            closed = yield from self._follow_and_close(arm, turn)
            if self.caught:
                return "the gripper is caught in the lamp, stopped"
            why = f"fingers at {arm.width:.2f}" if closed else f"{1000 * self.beside:.0f} mm beside"
            if closed and HELD[0] < arm.width < HELD[1]:
                self.note(f"lamp caught, fingers at {arm.width:.2f}")
                yield from arm.move_straight(self.hook - [0, 0, NECK - 0.002], _level(turn), 0.08)
                yield from arm.wait(0.3)
                if self.holds_lamp():
                    self.see_lamp(self.hook - [0, 0, NECK])
                    return None
                why = "it slipped away"
            elif closed and arm.width < 0.6:
                why += ", only the tips hold it"
            self.note(f"missed the lamp, once more ({why})")
            yield from arm.grip(False, 0.3)
        return "lamp not caught"

    def holds_lamp(self):
        return HELD[0] < self.w.left.width < HELD[1] + 0.03

    def _way_to_lamp(self, arm):
        """to a place in front of the lamp from where the arm can follow it"""
        rest, turns = np.mean(self.seen[-1000:], 0), []
        up = (self.hook - rest) / np.linalg.norm(self.hook - rest)  # the wind tilts the lamp, and the gripper with it
        for a in np.radians([-75, -55, -35, -15, 5]):
            z = np.array([np.cos(a), np.sin(a), 0])
            z = (z - up * (z @ up)) / np.linalg.norm(z - up * (z @ up))
            turns += [frame(z, s * np.cross(up, z)) for s in (1, -1)]

        def can_follow(q, wide):
            """the arm must also be free where the lamp may swing to"""
            if any(abs(q - b).max() < 0.5 for b in self.bad):
                return False
            if not self.plan.free_from_swings("left_", q):
                return False
            place, turn, _ = arm.pose(q)
            try:
                for x, y in ((0, 0), (wide, 0), (-wide, 0), (0, wide), (0, -wide)):
                    self.see_lamp(rest + [x, y, 0])
                    near = arm.solve(place + [x, y, 0.01], turn, q)
                    end = None if near is None else arm.solve(place + self.away * turn[:, 2] + [x, y, 0.01], turn, near)
                    if end is None or abs(end - q).max() > 1.3 or not self.plan.free("left_", near):
                        return False
                    if not self.plan.free("left_", end, near_lamp=x != 0 or y != 0):
                        return False
                hold = arm.solve(self.hook - [0, 0, NECK - 0.002], _level(turn), end)
                if hold is None or abs(hold - q).max() > 1.5:
                    return False
                self.see_lamp(self.hook - [0, 0, NECK])
                return self.plan.free("left_", hold, near_lamp=True)
            finally:
                self.see_lamp(rest)

        self.see_lamp(rest)
        for part in (1.0, 0.7):  # a gust may be over soon, so a little less room is still acceptable
            for self.away, self.wide in WAIT_AND_REACH:
                poses = [(rest - self.away * turn[:, 2], turn) for turn in turns]
                self.plan.swings = self._swings(part)
                way = self.plan.reach("left_", poses, lambda q: can_follow(q, self.wide), tries=12, search=150)
                self.plan.swings = []
                if way:
                    return way
        return None

    def _give_in(self, arm):
        """goes back, but follows every force, so that it does not pull at a lamp that is caught"""
        turn, start = arm.pose()[1], self.w.d.time
        while self.w.d.time - start < 1.5:
            f = arm.feel()[0]
            push = f / 250 if np.linalg.norm(f) > 20 else 0
            arm.drift(np.clip(push - 0.12 * turn[:, 2], -0.4, 0.4), 8 * arm.error(arm.pose()[0], turn)[1])
            self.lamp.see(*self._new_picture())
            yield
        self.caught = np.linalg.norm(arm.felt[:3]) > TOO_MUCH

    def _swings(self, part=1.0):
        """the middle of the last seconds and the ends of the swing in four directions"""
        seen = np.array(self.seen[-1000:])
        rest = seen.mean(0)
        far = part * (np.linalg.norm(seen[:, :2] - rest[:2], axis=1).max() + 0.02)
        return [rest + [x * far, y * far, 0] for x, y in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))]

    def _follow_and_close(self, arm, turn, patience=12.0):
        z, back, close, start = turn[:, 2], self.away, None, self.w.d.time
        grip, hits, before, k = None, 0, arm.angles.copy(), 0
        while self.w.d.time - start < patience:
            self.lamp.see(*self._new_picture())
            place, velocity = self.lamp.at(self.w.d.time + 0.04)
            place = place + DEEPER * z
            away = place - self.home
            far = np.linalg.norm(away[:2])
            if far > self.wide:  # too far: wait at the border
                place, velocity, back = self.home + away * self.wide / far, 0 * velocity, max(back, 0.08)
            way, w = arm.error(place - back * z, turn)
            # only across the fingers it has to be exact: there are 14 mm of space on each side
            across, _, ahead = np.abs(turn.T @ way)
            self.beside = across
            near = across < 0.010 and abs(way[2]) < 0.020
            if close is None:
                back = np.clip(back + (-0.25 if near else 0.15) * STEP, 0, self.away)
                if back == 0 and near and ahead < 0.015:
                    close, grip = self.w.d.time, arm.grip(True, 0.35)
            else:
                next(grip, None)
                slow = np.clip(1 - (self.w.d.time - close - 0.25) / 0.4, 0, 1)  # the arm has it: stop gently
                velocity, way = slow * velocity, slow * way
                if slow == 0:
                    return True
            arm.drift(velocity + 7 * way, 8 * w)
            k += 1
            if k % 5 == 0:  # every 20 ms: where will the arm be in 60 ms?
                ahead_of_time, before = arm.angles + 3 * (arm.angles - before), arm.angles.copy()
                if close is None and not self.plan.apart("left_", ahead_of_time):
                    self.note("too close to the other arm, going back")
                    yield from _both(arm.move_joints(self.held_from, 0.5), self.watch(30))
                    self.beside = across
                    return False
            hits = hits + 1 if close is None and np.linalg.norm(arm.feel()[0]) > TOUCH else 0
            if hits > 5:
                self.note("felt the lamp beside the fingers, going back")
                yield from self._give_in(arm)
                return False
            yield
        return False

    def let_go(self):
        """brings the lamp to where the wind lets it hang, so that it does not swing much, and lets go"""
        arm, rest = self.w.left, np.mean(self.seen[-1000:], 0)
        if self.holds_lamp():
            yield from arm.move_straight(rest, self.tilted, 0.08)
            yield from arm.wait(0.5)
        yield from arm.grip(False)
        place, turn, _ = arm.pose()
        yield from arm.move_straight(place - self.away * turn[:, 2], turn, 0.4)
        self.see_lamp(rest)
        yield from self._park_left()

    def back_off(self):
        """away from a lamp that it does not hold"""
        self.bad.append(self.held_from)
        arm = self.w.left
        yield from arm.grip(False, 0.3)
        place, turn, _ = arm.pose()
        yield from arm.move_straight(place - 0.15 * turn[:, 2], turn, 0.4)
        self.see_lamp(np.mean(self.seen[-1000:], 0))
        yield from self._park_left()
        yield from self.watch(4)

    def _park_left(self):
        """back to the pose for driving, if possible with much space around the lamp, because it swings"""
        for part in (1.0, 0.7, 0):
            self.plan.swings = self._swings(part)
            way = self.plan.way("left_", np.array(STOWED["left_"]), 150)
            self.plan.swings = []
            if way:
                break
        if not way and self.reached_by:  # the lamp swings so close that it cannot plan a way from here
            self.note("the left arm goes back on the way it came")
            way = self.reached_by[::-1]
        for q in way or []:
            yield from self.w.left.move_joints(q)

    def _park_right(self):
        """back on the same way. When it was planned, it was also free with a bulb in the hand"""
        yield from self._spin(0)  # screwing has wound up the last joint
        way = self.came_by[::-1]
        if self.w.right.width > 0.1:  # with a bulb it stays a little higher
            place, turn, _ = self.w.right.pose(way[-1])
            higher = self.w.right.solve(place + [0, 0, 0.04], turn, way[-1])
            if higher is not None and self.plan.way_is_free("right_", way[-2], higher):
                way[-1] = higher
        for q in way:
            yield from self.w.right.move_joints(q, 0.5 if self.w.right.width > 0.1 else 1.0)

    # Both arms

    def work(self, new_bulb):
        """screws a new bulb in or takes the old one out. Returns None or what went wrong"""
        why = yield from self.hold_and_reach(["hand" if new_bulb else "lamp"])
        if why:
            return why
        why = yield from (self.screw_in() if new_bulb else self.screw_out())
        yield from self._park_right()
        self.plan.bulb_at = ["hand" if self.w.right.width > 0.1 else "lamp"]
        yield from self.let_go()
        return why

    def hold_and_reach(self, bulb_at):
        """The left arm holds the lamp, the right gripper is below it. If one of them has no free way, the left one takes
        the lamp from another side."""
        self.plan.bulb_at = bulb_at
        yield from self.watch(4)
        for _ in range(3):
            why = yield from self.catch()
            if why == "lamp not caught":
                self.note("trying it from another side")
                yield from self.back_off()
                continue
            if why:
                return why
            yield from self.find_socket()
            now, self.plan.bulb_at = self.plan.bulb_at, ["lamp", "hand"]  # one on the way there, the other one back
            why = yield from self.go_below(-0.10)
            if not why:
                break
            self.plan.bulb_at = now
            self.note(f"{why}, taking it from another side")
            self.bad.append(self.held_from)
            yield from self.let_go()
            yield from self.watch(4)
        return why

    # The right arm

    def find_socket(self):
        """from below, average over half a second"""
        places, axes = [], []
        for _ in range(round(0.5 / STEP)):
            p, a = self.w.eyes.socket()
            places.append(p), axes.append(a)
            yield
        self.axis = np.mean(axes, 0) / np.linalg.norm(np.mean(axes, 0))
        self.place = np.mean(places, 0)

    def go_below(self, depth):
        """the point between the fingers comes to where the middle of the glass is, if the bulb is so deep in the socket"""
        arm, goal = self.w.right, self.place + self.axis * (depth + GLASS_AT)
        poses = [(goal, frame(self.axis, [1, 0, 0]))]

        def can_go_up(q):
            """free on the whole way up, with the gripper turned in every direction?"""
            place, turn, _ = arm.pose(q)
            for up in (0, 0.04, 0.08, DEPTH - depth):
                q = arm.solve(place + up * self.axis, turn, q)
                if q is None:
                    return False
                for a in np.linspace(-np.pi, np.pi, 13):
                    if not self.plan.free("right_", np.r_[q[:5], a], near_lamp=up > 0.05):
                        return False
            return True

        for search in (200, 600):  # a short search in all of them first. One turn is left in both directions
            way = self.plan.reach("right_", poses, can_go_up, tries=60, last=0, search=search)
            if way:
                break
        if not way:
            return "no way below the lamp"
        self.came_by = [arm.angles.copy(), *way]
        for q in way:
            yield from arm.move_joints(q, 0.5 if arm.width > 0.1 else 1.0)
        yield from arm.zero()

    def up_to(self, depth, speed=0.10):
        arm = self.w.right
        turn = arm.pose()[1]
        yield from arm.move_straight(self.place + self.axis * (depth + GLASS_AT), turn, speed)

    def press(self, force, seconds=None, turn_to=None, stop=None, limit=3.0):
        """pushes along the socket with a force and gives in sideways. Turns the last joint, if wanted.

        Returns "too much force", "lamp lost", "stuck" if the torque gets larger than the limit, "stopped" if `stop` says so, otherwise None"""
        arm, axis = self.w.right, self.axis
        stuck, speed, start = 0, 0.0, self.w.d.time
        way = 0 if turn_to is None else np.sign(turn_to - arm.angles[5])
        while seconds is None or self.w.d.time - start < seconds:
            f, t = arm.feel()
            if np.linalg.norm(f) > TOO_MUCH:
                self.note(f"{np.linalg.norm(f):.0f} N is too much, stopped")
                return "too much force"
            if not self.holds_lamp():
                return "lamp lost"
            place, turn, _ = arm.pose()
            along = np.clip((force + f @ axis) / SOFTNESS, -FORCE_SPEED, FORCE_SPEED)
            side = self.place - place + f / SPRING
            side -= axis * (side @ axis)
            if turn_to is not None:
                if (turn_to - arm.angles[5]) * way < 0.02:
                    return None
                speed = min(TURN_SPEED, speed + 15 * STEP)
            arm.drift(along * axis + 5 * side, 8 * np.cross(turn[:, 2], axis) + way * speed * axis)
            stuck = stuck + 1 if way and -way * (t @ axis) > limit else 0
            if stuck > 15:
                return "stuck"
            if stop and stop():
                return "stopped"
            yield

    def height(self):
        return (self.w.right.pose()[0] - self.place) @ self.axis

    def comes_off(self, force=PULL):
        """a short pull: does the bulb come along?"""
        yield from self.press(0, 0.15)
        start = self.height()
        why = yield from self.press(-force, 0.35, stop=lambda: start - self.height() > 0.004)
        return why == "stopped"

    def find_middle(self):
        """touches the bulb gently with the palm, then goes back by a known distance"""
        heights = []

        def touched():
            heights.append(self.height())
            return len(heights) > 60 and heights[-1] - heights[-50] < 0.0004

        yield from self.press(FEEL, 4.0, stop=touched)
        arm = self.w.right
        place, turn, _ = arm.pose()
        yield from arm.move_straight(place - self.axis * self.plan.gap, turn, 0.06)

    def grip_again(self, turn_to):
        arm = self.w.right
        yield from arm.grip(False)
        yield from self._spin(turn_to)
        yield from self.find_middle()
        yield from arm.grip(True)
        if arm.width > 0.6:
            return "no bulb between the fingers"

    def _spin(self, turn_to):
        """turns only the last joint while the fingers are open"""
        arm = self.w.right
        start = arm.angles.copy()
        for part in smooth(1.9 * abs(turn_to - start[5]) / TURN_SPEED + 0.1):
            arm.aim(np.r_[start[:5], start[5] + part * (turn_to - start[5])])
            arm.feel()
            yield

    def screw_in(self, tries=2):
        """if it fails twice, the bulb is crooked in the fingers, and more tries would only make it worse"""
        for _ in range(tries):
            why = yield from self._screw_in_once()
            if why not in ("bulb is not in the thread", "too much force"):
                return why
            self.note(f"{why}, once more")
            yield from self.up_to(-0.02)
            if self.w.right.width > 0.6:
                return "bulb lost"
            yield from self._spin(0)
            yield from self.find_socket()
        return why

    def _screw_in_once(self):
        """First backwards as far as the wrist can turn, then forwards until it is tight. So the thread catches at the first
        chance, and at least 0.9 turns are in before the fingers open. With less, the bulb can fall."""
        full = 1.9 * np.pi
        yield from self.up_to(-0.006)
        yield from self.press(PUSH, 1.0)
        why = yield from self.press(PUSH, turn_to=-full, limit=TIGHT)
        if why in STOP:
            return why
        for grips in range(1, 7):
            height, angle = self.height(), self.w.right.angles[5]
            why = yield from self.press(PUSH, turn_to=full, limit=TIGHT)
            if why in STOP:
                return why
            rises = self.height() - height
            expected = PITCH * (self.w.right.angles[5] - angle) / (2 * np.pi)
            too_little = rises < (0.003 if grips == 1 else 0.6 * expected)
            if (yield from self.comes_off()) or why != "stuck" and too_little:
                return "bulb is not in the thread"
            if grips == 1:
                self.note(f"in the thread, {1000 * rises:.1f} mm")
            if why == "stuck":
                deep = 1000 * (self.height() - GLASS_AT)
                self.note(f"tight after {grips} grips, {deep:.0f} mm deep")
                yield from self.press(0, 0.2)
                yield from self.w.right.grip(False)
                yield from self.up_to(-0.10)
                return None if deep > 17 else "stuck too early"
            why = yield from self.grip_again(-full)
            if why:
                return why
        return "never got tight"

    def screw_out(self):
        full = 1.9 * np.pi
        yield from self.up_to(DEPTH - 0.03)
        why = yield from self.grip_again(full)
        for grips in range(1, 7):
            if why:
                return why
            why = yield from self.press(-1, turn_to=-full, limit=3.0)
            if why == "lamp lost":
                return why
            if (yield from self.comes_off()):
                self.note(f"old bulb is out after {grips} grips")
                yield from self.up_to(-0.10)
                return None if self.w.right.width < 0.6 else "bulb lost"
            why = yield from self.grip_again(full)
        return "bulb does not come out"


def _level(turn):
    """the same direction, but horizontal"""
    z, up = turn[:, 2] * [1, 1, 0], np.array([0, 0, 1.0])
    x = np.cross(up, z)
    return frame(z, x * np.sign(x @ turn[:, 0]))


def _both(main, beside):
    """runs a second motion as long as the first one"""
    for _ in main:
        next(beside, None)
        yield


__all__ = ["CABLE", "Job", "SOCKET"]
