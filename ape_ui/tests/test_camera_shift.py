"""Station check, side camera (camera_shift.py), without ROS.

Run from ape_ui/ with fastapi, httpx and pytest importable:
    python -m pytest -q tests/test_camera_shift.py
tests/data/plate_*.png are the base-plate region of real workspace frames (2026-11-26 s05, 2026-11-28 s17, and an
evaluation run of 2026-11-28 16:45 when the camera pointed 34 px higher); the expected shifts are those measured by
the validation on the whole video archive (~/rwr_task2/logs/station_check on the Training machine).
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import camera_shift as M  # noqa: E402

CS = M.CameraShift()


def frame_from_region(region_bgr):
    """A 960x540 frame with this base-plate region in its place (the rest grey)."""
    f = np.full((540, 960, 3), 90, np.uint8)
    x0, x1, y0, y1 = CS.region
    f[y0:y1, x0:x1] = region_bgr
    return f


def shifted_reference(dx, dy):
    """The reference crop moved by (dx, dy) px, with the image around it taken from the edges."""
    ref = np.clip(CS.ref, 0, 255).astype(np.uint8)
    big = cv2.copyMakeBorder(ref, 60, 60, 60, 60, cv2.BORDER_REPLICATE)
    warp = np.float32([[1, 0, dx], [0, 1, dy]])
    moved = cv2.warpAffine(big, warp, (big.shape[1], big.shape[0]), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
    return cv2.cvtColor(moved[60:-60, 60:-60], cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("dx,dy", [(0, 0), (1.5, -2.3), (-0.7, 8.1), (0.4, 2.1), (-3.0, -15.0)])
def test_known_shift_of_the_reference_is_found(dx, dy):
    r = CS.measure(frame_from_region(shifted_reference(dx, dy)))
    assert r["ok"], r
    assert abs(r["dx"] - dx) < 0.25 and abs(r["dy"] - dy) < 0.25, r


@pytest.mark.parametrize("name,dx,dy,inside", [("s05", 0.16, 2.15, True), ("s17", 0.18, 7.41, True), ("eval28", -2.41, -34.35, False)])
def test_real_frames(name, dx, dy, inside):
    img = cv2.imread(str(HERE / "data" / f"plate_{name}.png"))
    r = CS.measure(frame_from_region(img))
    assert r["ok"], r
    assert abs(r["dx"] - dx) < 0.1 and abs(r["dy"] - dy) < 0.1, r
    assert abs(r["sift"][0] - r["ecc"][0]) < 1 and abs(r["sift"][1] - r["ecc"][1]) < 1
    assert CS.known(r["dx"], r["dy"]) is inside


def test_no_image_or_covered_plate_gives_no_number():
    assert CS.measure(None)["ok"] is False
    assert CS.measure(np.zeros((270, 480, 3), np.uint8))["ok"] is False
    covered = CS.measure(np.zeros((540, 960, 3), np.uint8))   # all black: the plate cannot be seen
    assert covered["ok"] is False and covered["problem"]


def test_known_positions():
    # the two camera positions of the training data: 26 Nov (s05-s16) +0.27/+2.12, 28-29 Nov (s17-s20) -0.05/+7.53
    assert CS.known(0.3, 2.1) and CS.known(-0.1, 7.5)
    assert CS.known(-0.67, 8.08)                  # s20
    assert CS.known(-1.3, 7.5)                    # the evaluations of 29 Nov evening, 1.0-1.3 px off
    assert not CS.known(0.0, 5.0)                 # between the two: never recorded there
    assert not CS.known(0.0, 0.0)                 # s04 itself is 2.1 px from the 26 Nov position
    assert not CS.known(-2.4, -34.3)              # 28 Nov 16:45
    assert CS.known(0.27, 3.6) and not CS.known(0.27, 3.65)   # 1.5 px is the limit
    assert CS.nearest(0.0, 7.0)[0].startswith("28-29 Nov")


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_watch_status_and_window():
    clock = Clock()
    w = M.CameraWatch(CS, clock=clock)
    assert w.status()["state"] == "unknown"
    for i, dy in enumerate([7.4, 7.5, 7.6]):
        clock.t = 1000 + 3 * i
        w.add({"ok": True, "dx": 0.0, "dy": dy})
    w.add({"ok": False, "problem": "the base plate is covered (arm, cables or arena)"}, t=1009)
    st = w.status()
    assert st["state"] == "ok" and st["dy"] == 7.5 and st["n"] == 3 and st["tried"] == 4
    clock.t = 1100
    assert w.status()["state"] == "unknown"                  # nothing in the last minute
    for i in range(3):
        w.add({"ok": True, "dx": -2.4, "dy": -34.3}, t=1100 + i)
    clock.t = 1103
    assert w.status()["state"] == "outside"
    win = w.window(999, 1007)                                # the first three (and the covered one at 1009, +5 s)
    assert win["state"] == "ok" and win["n"] == 3 and win["at_known_position"] is True and win["reference"].startswith("s04")
    assert win["nearest_position"].startswith("28-29 Nov") and win["distance_px"] < 0.1
    assert w.window(2000, 2010)["state"] == "unknown"


# -- the server ----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def S():
    ws = Path(tempfile.mkdtemp(prefix="ape_cam_ws_"))
    (ws / "data" / "raw" / "syn_test").mkdir(parents=True)
    os.environ.update(RWR_WS=str(ws), APE_SETTINGS_FILE=str(ws / "ape_settings.json"))
    sys.argv = ["server.py"]
    import server
    server.operate.dataset = "syn_test"
    server.operate.stop_tail = False   # tail on by default since 2026-12-01; these tests stop and save at once
    server.bg.wake = lambda: None
    server.bg.suspend_now = lambda: None
    server.station.register = lambda session, labels, **kw: ""

    class Fake(server.RosMonitor):
        def __init__(self):
            real = server.threading.Thread
            server.threading.Thread = lambda *a, **k: type("NoThread", (), {"start": lambda self: None})()
            try:
                super().__init__()
            finally:
                server.threading.Thread = real

        def ready(self, key):
            return True

        def call(self, key, data=None, timeout=5.0):
            if key == "rec_save":
                (server.RAW / "syn_test" / "20261130_120000.h5").write_bytes(b"h5")
            return True, ""

    server.monitor = Fake()
    return server


def test_station_box_and_meta(S):
    from fastapi.testclient import TestClient
    c = TestClient(S.app)
    assert S.camwatch is not None
    S.camwatch.items.clear()
    st = c.get("/api/status").json()
    cam_items = lambda st: [i for i in st["station"]["items"] if i["key"] == "side_camera"]   # the config-file items are tested elsewhere
    assert "station_check" in st["features"] and cam_items(st) == [] and st["station"]["camera"]["state"] == "unknown"

    # the camera where it was on 28 Nov at 16:45: a warning in the box
    img = frame_from_region(cv2.imread(str(HERE / "data" / "plate_eval28.png")))
    for _ in range(3):
        S.camwatch.observe(img)
    items = cam_items(c.get("/api/status").json())
    assert len(items) == 1 and items[0]["level"] == "warn"
    assert "dy -34.4" in items[0]["detail"] and "s04" in items[0]["detail"] and "26 Nov (s05-s16)" in items[0]["detail"]

    # a demo recorded meanwhile: its .meta.json says where the camera was
    S.operate.rec_start(); time.sleep(0.2); S.operate.rec_stop()
    S.operate.rec_save({"colour": "red"})
    end = time.time() + 3
    while S.operate.rec != "idle" and time.time() < end:
        time.sleep(0.05)
    meta = json.loads((S.RAW / "syn_test" / "20261130_120000.meta.json").read_text())
    cam = meta["side_camera"]
    assert cam["state"] == "outside" and cam["at_known_position"] is False and abs(cam["dy"] + 34.35) < 0.1
    assert cam["distance_px"] > 30 and cam["warn_px"] == 1.5 and len(cam["known_positions"]) == 2

    # back at the s17 position: the warning goes away
    S.camwatch.items.clear()
    img = frame_from_region(cv2.imread(str(HERE / "data" / "plate_s17.png")))
    for _ in range(2):
        S.camwatch.observe(img)
    assert cam_items(c.get("/api/status").json()) == []
