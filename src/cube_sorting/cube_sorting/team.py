"""Shares the cubes of one bin between several arms. Knows nothing about ROS."""


class Team:
    """Only one arm may be above the bin. While it puts its cube away, another one can already take the next cube."""

    def __init__(self, arms) -> None:
        self.arms = list(arms)
        self.busy = set()
        self.in_bin = None  # the arm above the bin
        self._last = len(self.arms) - 1

    def start(self) -> str | None:
        """Send an arm to the bin. None: the bin is not free, or every arm is still busy."""
        if self.in_bin is not None:  # only an arm that got stuck there may try again
            if self.in_bin in self.busy:
                return None
            self.busy.add(self.in_bin)
            return self.in_bin
        order = [(self._last + i) % len(self.arms) for i in range(1, len(self.arms) + 1)]  # the last one comes last
        for index in order:
            arm = self.arms[index]
            if arm not in self.busy:
                self._last = index
                self.busy.add(arm)
                self.in_bin = arm
                return arm
        return None

    def left_bin(self, arm: str) -> None:
        if self.in_bin == arm:
            self.in_bin = None

    def stuck(self, arm: str) -> None:
        """The arm gave up, but it is still above the bin. The others have to stay away."""
        self.busy.discard(arm)

    def finished(self, arm: str) -> None:
        """The arm can take the next cube. It is also out of the bin."""
        self.left_bin(arm)
        self.busy.discard(arm)
