"""Both robots work along the wall at the same time: robot 1 inserts the rods, robot 2 follows and screws on the nuts."""

from env import NutTask, RodTask
from evaluate import LIMIT, Policy
from scene import FIXER, INSERTER, PARKING, hole_position
from world import World

DISTANCE = 2  # holes between the robots, because a robot is 0.8 m long


class Team:
    def __init__(self, holes: int, seed: int, rod_policy: str, nut_policy: str):
        self.holes = holes
        self.world = World((INSERTER, FIXER), parts=holes)
        self.rods, self.nuts = RodTask(seed, self.world), NutTask(seed + 1, self.world)
        self.policies = {self.rods: Policy(rod_policy), self.nuts: Policy(nut_policy)}
        self.inserted, self.tight = {}, {}  # hole: whether it worked
        self.doing = {self.rods: "", self.nuts: ""}
        self.on_look = None  # is called with a task and the pictures that its network gets
        self.rods.place_in_front(-1)
        self.nuts.place_in_front(-1 - DISTANCE)
        self.world.fill_trays()

    def work(self) -> None:
        self.world.run(self._insert_rods(), self._screw_nuts())

    def _insert_rods(self):
        task = self.rods
        for hole in range(self.holes):
            self.doing[task] = "drives to the next hole"
            yield from task.drive_to(hole)
            self.doing[task] = "takes a rod"
            yield from task.take_part(hole)
            self.doing[task] = "network inserts the rod"
            done = yield from self._use_network(task)
            if done:
                self.world.fix(task.part)  # as mortar would do
            self.inserted[hole] = done
            self.doing[task] = "lets go"
            yield from task.let_go()
        self.doing[task] = "makes room"
        yield from task.robot.drive([hole_position(self.holes - 1 + DISTANCE)[0], PARKING[1], 0])
        self.doing[task] = "has finished"

    def _screw_nuts(self):
        task = self.nuts
        for hole in range(self.holes):
            self.doing[task] = "waits for robot 1"
            while hole not in self.inserted or not self._is_free(hole):
                yield
            if not self.inserted[hole]:
                self.tight[hole] = False
                continue
            self.doing[task] = "drives to the next rod"
            yield from task.drive_to(hole)
            self.doing[task] = "takes a nut"
            yield from task.take_part(hole)
            self.doing[task] = "network puts the nut on"
            done = yield from self._use_network(task)
            if done:
                self.doing[task] = "turns the nut"
                done = yield from task.screw_on()
            self.tight[hole] = done
            self.doing[task] = "lets go"
            yield from task.let_go()
        self.doing[task] = "has finished"

    def _is_free(self, hole: int) -> bool:
        """Robot 1 is far enough away from a hole."""
        return self.rods.robot.base[0] > hole_position(hole + DISTANCE)[0] - 0.05

    def _use_network(self, task):
        policy = self.policies[task]
        policy.waiting.clear()
        for _ in range(LIMIT):
            action = policy.act(task, self.on_look and (lambda pictures: self.on_look(task, pictures)))
            if (yield from task.move(action)):
                return True
        return False
