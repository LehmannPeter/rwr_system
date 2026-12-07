"""The failed-grasp rule (grasp_watch.py), without ROS or a robot.

Run from ape_ui/: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_grasp_watch.py
What APE does when the rule is due (stop, move to center, start again) is tested in tests/test_demo_day.py."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import grasp_watch as G  # noqa: E402

OPEN_FLEX, CLOSED_FLEX = 0.10, 0.60


def closing(w, steps, current, flex=CLOSED_FLEX):
    """One hand closing of `steps` policy steps; current: mA per step (a number, a list, or None). Returns the outcome."""
    values = current if isinstance(current, list) else [current] * steps
    w.step(OPEN_FLEX, 100.0)
    out = [w.step(flex, values[i]) for i in range(steps)]
    assert all(o is None for o in out)
    return w.step(OPEN_FLEX, values[-1])


def test_held_and_failed_closings():
    w = G.GraspWatch(3)
    assert closing(w, 20, 900.0) == "held" and w.streak == 0
    assert closing(w, 20, 130.0) == "failed" and w.streak == 1
    assert closing(w, 20, -900.0) == "held" and w.streak == 0            # the sign of the current does not matter
    assert closing(w, 20, [900.0] * 4 + [130.0] * 16) == "failed"        # too short to be a held cube
    assert closing(w, 30, [900.0] * 10 + [130.0] * 20) == "failed"       # held, then lost on the way
    assert closing(w, 30, [900.0] * 24 + [130.0] * 6) == "held"          # the current drops just before the opening
    assert w.counts == {"held": 3, "failed": 3, "unknown": 0}


def test_due_after_fails_in_a_row_only():
    w = G.GraspWatch(3)
    for _ in range(2):
        closing(w, 15, 130.0)
    assert not w.due
    closing(w, 15, 900.0)                 # a held cube ends the row
    for _ in range(2):
        closing(w, 15, 130.0)
    assert w.streak == 2 and not w.due
    closing(w, 15, 130.0)
    assert w.due
    w.clear_streak()
    assert not w.due and w.streak == 0
    off = G.GraspWatch(0)
    for _ in range(10):
        closing(off, 15, 130.0)
    assert off.streak == 10 and not off.due   # 0 = never


def test_missing_current_never_counts_as_failed():
    w = G.GraspWatch(2)
    closing(w, 15, 130.0)
    assert closing(w, 15, None) == "unknown" and w.streak == 1            # neither failed nor a good grasp
    assert closing(w, 20, [None] * 12 + [130.0] * 8) == "unknown"         # known for less than half of the closing
    assert not w.due
    assert closing(w, 20, [None] * 8 + [900.0] * 12) == "held"


def test_hysteresis_and_a_run_that_starts_closed():
    w = G.GraspWatch(1)
    assert w.step(0.50, 130.0) is None        # the run starts with the hand closed (limp from the last run)
    for _ in range(5):
        assert w.step(0.50, 130.0) is None
    assert w.step(OPEN_FLEX, 130.0) is None and w.streak == 0   # that opening is not an attempt
    for flex in (0.30, 0.35, 0.30, 0.27):     # between OPEN and CLOSED: not a closing
        assert w.step(flex, 130.0) is None
    assert w.step(0.40, 130.0) is None
    for flex in (0.30, 0.27, 0.30):           # closed until below OPEN
        assert w.step(flex, 130.0) is None
    assert w.step(0.25, 130.0) == "failed" and w.due
    w.reset()
    assert w.closed is None and w.streak == 0 and w.counts["failed"] == 1
