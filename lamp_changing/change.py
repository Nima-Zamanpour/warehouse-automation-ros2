"""The whole change: the left arm holds the lamp all the time, the right one takes the old bulb out and puts a new one in."""

import numpy as np
from husky import BOX_AT, RACK, RACK_GLASS, STOWED
from robot import frame
from skills import Job

UP = 0.10  # m, so far above a bulb or the box a way ends. The rest is straight


class Change(Job):
    def __init__(self, world, slots, lamp_empty=False):
        """`slots` are the places in the rack that still have a new bulb. It takes them from this list"""
        super().__init__(world)
        self.slots, self.lamp_empty = slots, lamp_empty

    def change(self):
        """Returns None or what went wrong. `lamp_empty` says whether the old bulb is already out"""
        why = yield from self._change()
        now = self.w.look_at_lamp()
        self.lamp_empty = now == "empty"
        if now == "lit":
            why = None
        elif not why:
            why = "the lamp stays dark"
        for _ in range(4):
            if self.caught or self.folded("left_"):
                break
            yield from self.watch(3)
            yield from self._park_left()
        if self.caught or not self.folded("left_"):
            return f"needs help: {why or 'the left arm is not folded'}"
        if self.holds_bulb() or not self.folded("right_"):  # without the left arm in the way, there is more room
            yield from self._empty_hand()
        if self.holds_bulb() or not self.folded("right_"):
            return f"needs help: {why}, and the right arm is not free"
        return why

    def _empty_hand(self):
        yield from self.watch(3)
        self.see_lamp(np.mean(self.seen[-1000:], 0))
        self.plan.swings = self._swings()
        if self.holds_bulb():
            yield from self.put_away(search=600)
        for q in self.plan.way("right_", np.array(STOWED["right_"])) or []:
            yield from self.w.right.move_joints(q)
        self.plan.swings = []

    def holds_bulb(self):
        return 0.1 < self.w.right.width < 0.6

    def folded(self, side):
        return abs(self.w.arms[side].angles[:5] - STOWED[side][:5]).max() < 0.1

    def _change(self):
        why = yield from self.hold_and_reach(["lamp", "hand"])
        if why:
            return why
        if not self.lamp_empty:
            why = yield from self.screw_out()
            self.lamp_empty = not why
            yield from self._park_right()
            if not why:
                why = yield from self.put_away()
        else:
            yield from self._park_right()
        for _ in range(2):
            if why or not self.slots:
                break
            why = (yield from self.take_new()) or (yield from self.new_one_in())
            if not why or not self.holds_lamp():
                break
            self.note(f"{why}, trying another bulb")
            if self.holds_bulb():
                thrown = yield from self.put_away()
                if thrown:
                    break
        self.plan.bulb_at = ["hand", "lamp"]
        yield from self.let_go()
        return why or ("no new bulbs left" if self.lamp_empty else None)

    def new_one_in(self):
        for q in self.came_by[1:]:  # the way below the lamp is known, and nothing has moved
            yield from self.w.right.move_joints(q, 0.5)
        yield from self.w.right.zero()
        yield from self.find_socket()
        why = yield from self.screw_in()
        yield from self._park_right()
        if not why:
            self.lamp_empty = False
        return why

    def put_away(self, search=150):
        """drops the bulb in the hand into the box"""
        place = np.array([*BOX_AT, RACK_GLASS + 0.02])
        way = self._way_above(place, [0, np.pi / 2, -np.pi / 2, np.pi, np.pi / 4, -np.pi / 4], search)
        if not way:
            return "no way to the box"
        yield from self._visit(place, way, closed=False)
        self.w.dropped()
        self.note("bulb is in the box")
        return None

    def take_new(self):
        """from the first place in the rack that the arm can reach"""
        yield from self.w.right.grip(False)
        for slot in self.slots:  # the fingers must not close towards the bulbs beside it
            place = np.array([*RACK[slot], RACK_GLASS])
            way = self._way_above(place, [0, np.pi, 0.35, -0.35, np.pi + 0.35, np.pi - 0.35])
            if way:
                break
        else:
            return "no way to the new bulbs"
        self.slots.remove(slot)
        self.w.next_bulb(slot)
        yield from self._visit(place, way, closed=True)
        if not self.holds_bulb():
            return "no new bulb between the fingers"
        self.note(f"took new bulb {slot + 1}")
        return None

    def _way_above(self, place, sides, search=150):
        arm, self.plan.bulb_at = self.w.right, ["hand", "lamp"]
        poses = [(place + [0, 0, UP], frame([0, 0, -1], [np.cos(a), np.sin(a), 0])) for a in sides]

        def can_go_down(q):
            above, turn, _ = arm.pose(q)
            self.plan.at_rack, end = True, q
            try:
                for down in (0.5 * UP, UP):
                    end = arm.solve(above - [0, 0, down], turn, end)
                    if end is None or abs(end - q).max() > 1.5 or not self.plan.free("right_", end):
                        return False
                return True
            finally:
                self.plan.at_rack = False

        return self.plan.reach("right_", poses, can_go_down, tries=20, search=search)

    def _visit(self, place, way, closed):
        """opens or closes the gripper there and comes back on the same way"""
        arm, start = self.w.right, self.w.right.angles.copy()
        for q in way:
            yield from arm.move_joints(q, 1.0 if closed else 0.5)
        turn = arm.pose()[1]
        yield from arm.move_straight(place, turn, 0.10)
        yield from arm.grip(closed)
        yield from arm.wait(0.5)
        yield from arm.move_straight(place + [0, 0, UP], turn, 0.10)
        for q in [*way[::-1][1:], start]:
            yield from arm.move_joints(q, 0.5 if closed else 1.0)
