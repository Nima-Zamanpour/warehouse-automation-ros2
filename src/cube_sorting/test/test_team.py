import random

from cube_sorting.team import Team


def test_two_arms_take_turns():
    team = Team(["a", "b"])
    assert team.start() == "a"
    assert team.start() is None  # b is free, but a is above the bin
    team.left_bin("a")
    assert team.start() == "b"  # while a puts its cube away
    team.left_bin("b")
    assert team.start() is None
    team.finished("a")
    assert team.start() == "a"


def test_one_arm_goes_on_alone_while_the_other_is_busy():
    team = Team(["a", "b"])
    assert team.start() == "a"
    team.left_bin("a")
    for _ in range(3):
        assert team.start() == "b"
        team.finished("b")
    team.finished("a")
    assert team.start() == "a"


def test_one_arm_alone():
    team = Team(["a"])
    assert team.start() == "a"
    team.left_bin("a")
    assert team.start() is None
    team.finished("a")
    assert team.start() == "a"


def test_an_arm_that_is_stuck_keeps_the_bin():
    team = Team(["a", "b"])
    team.start()
    team.left_bin("b")  # does not own it
    team.finished("b")
    assert team.in_bin == "a" and team.start() is None
    team.stuck("a")
    assert team.start() == "a"  # it tries again itself, b never comes
    assert team.start() is None
    team.finished("a")
    assert team.start() == "b"


def test_never_two_arms_above_the_bin():
    rng = random.Random(1)
    team, above, busy = Team(["a", "b", "c"]), set(), set()
    for _ in range(5000):
        arm = rng.choice("abc")
        match rng.choice(["start", "left", "finished"]):
            case "start":
                if (started := team.start()) is not None:
                    assert not above and started not in busy
                    above, busy = {started}, busy | {started}
            case "left" if arm in above:
                team.left_bin(arm)
                above.clear()
            case "finished" if arm in busy:
                team.finished(arm)
                above.discard(arm)
                busy.discard(arm)
        assert team.in_bin == next(iter(above), None)
