"""Cube tracker of the Target panel (place_detect.py) and Auto next, without ROS.

Run from ape_ui/ with numpy, opencv, fastapi, httpx and pytest importable:
    python -m pytest -q tests/test_place_detect.py      (on its own: it imports the server with its own workspace)
"""
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import place_detect as P  # noqa: E402
from target import Target  # noqa: E402

BGR = {"red": (20, 20, 220), "blue": (200, 90, 20), "yellow": (0, 215, 255), "wood": (70, 140, 200)}


def wrist(cube=None, surface=None):
    """A wrist image (BGR, 960x540): wooden floor, a cube under the fingers, a coloured surface on the left."""
    im = np.full((540, 960, 3), BGR["wood"], np.uint8)
    if surface:
        im[:, :480] = BGR[surface]
    if cube:
        im[140:380, 540:780] = BGR[cube]
    return im


def cycle(det, target, cube, surface, t=0.0, hold=15):
    """Hand open, closed for `hold` steps with `cube` in it, then open over `surface`. Returns the event."""
    assert det.step(t, 0.1, wrist(), target) is None
    for i in range(hold):
        assert det.step(t + 0.1 * (i + 1), 0.6, wrist(cube), target) is None
    det.step(t + 0.1 * (hold + 1), 0.6, wrist(cube, surface), target)
    return det.step(t + 0.1 * (hold + 2), 0.1, wrist(cube, surface), target)


def test_placed_only_with_target_cube_over_its_surface():
    det = P.PlaceDetector()
    assert cycle(det, "blue", "blue", "blue")["kind"] == "placed"
    assert cycle(det, "blue", "red", "red", t=10)["kind"] == "wrong_cube"
    e = cycle(det, "yellow", "yellow", None, t=20)
    assert e["kind"] == "not_over_surface" and e["cube"] == "yellow"
    assert cycle(det, "red", None, "red", t=30)["kind"] == "empty"            # empty hand over the right surface
    assert cycle(det, "red", "red", "red", t=40, hold=2)["kind"] == "empty"   # too short to have seen a cube
    assert det.counts == {"placed": 1, "wrong_cube": 1, "not_over_surface": 1, "empty": 2}
    assert det.info(50.0)["last"]["kind"] == "empty"


def test_no_event_without_hand_or_while_open():
    det = P.PlaceDetector()
    assert det.step(0, None, wrist("red", "red"), "red") is None
    for i in range(20):
        assert det.step(i * 0.1, 0.1, wrist("red", "red"), "red") is None   # hand open all the time
    det2 = P.PlaceDetector()
    assert det2.step(0, 0.6, wrist("red"), "red") is None                   # starts closed: no votes before
    assert det2.step(0.1, 0.1, wrist("red", "red"), "red")["kind"] == "empty"


def test_auto_next_in_target(tmp_path):
    t = Target(tmp_path / "s.json", rng=random.Random(1))
    t.set_enabled(True)
    first, count = t.colour, sum(t.counts.values())
    assert t.placed() is False and t.colour == first          # auto is off by default
    t.set_auto(True)
    assert Target(tmp_path / "s.json").auto is True            # kept across restarts
    t.recording_started(t.clock())
    assert t.placed(hand=0.1) is True and sum(t.counts.values()) == count + 1
    assert t.log[-1]["source"] == "auto"
    t.recording_stopped()
    assert t.meta()["auto_next"] is True
    t.set_mode("manual")
    assert t.placed() is False                                 # manual mode: only the buttons change the target
    t.set_mode("random"); t.set_enabled(False)
    assert t.placed() is False


class Msg:
    def __init__(self, bgr):
        self.encoding, self.height, self.width = "bgr8", bgr.shape[0], bgr.shape[1]
        self.step, self.data = bgr.shape[1] * 3, bgr.tobytes()


def test_server_tracker_switches_target(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    monkeypatch.setenv("RWR_WS", str(tmp_path))
    monkeypatch.setenv("APE_SETTINGS_FILE", str(tmp_path / "ape_settings.json"))
    monkeypatch.setattr(sys, "argv", ["server.py"])
    import server as S

    class Mon:
        stamps, tele, frames = {}, {}, {}

        def publish_target(self):
            pass

    monkeypatch.setattr(S, "monitor", Mon())
    S.target.set_mode("random"); S.target.set_enabled(True); S.target.set_auto(True)
    S.target.set("blue")
    tr = S.CubeTracker()
    now = [time.time()]

    def feed(flex, image):
        now[0] += 0.1
        Mon.stamps["hand_cmd"] = [now[0]]
        Mon.tele["hand_cmd"] = [flex] * 17
        if image is not None:
            Mon.frames[tr.CAM] = (now[0], Msg(image))
        return tr.step(now[0])

    feed(0.1, wrist())
    for _ in range(12):
        feed(0.6, wrist("blue"))
    feed(0.6, wrist("blue", "blue"))
    changes = sum(S.target.counts.values())
    e = feed(0.1, wrist("blue", "blue"))
    assert e["kind"] == "placed" and e["switched"] and sum(S.target.counts.values()) == changes + 1
    assert tr.info()["counts"]["placed"] == 1 and tr.info()["fresh"]
    # the wrist camera stops: an opening is not trusted, the target stays
    S.target.set("red")
    feed(0.1, None)
    for _ in range(15):
        feed(0.6, None)
    changes = sum(S.target.counts.values())
    e = feed(0.1, None)
    assert e["kind"] == "empty" and not e["switched"] and sum(S.target.counts.values()) == changes
    S.target.set_auto(False); S.target.set_enabled(False)
    assert tr.step(now[0] + 0.1) is None and tr.info()["fresh"] is False
