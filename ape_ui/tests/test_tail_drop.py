"""Keep recording after Stop (the tail) and the drop poses, without ROS: the server with a stand-in for its ROS node.

Run from ape_ui/ with fastapi, httpx and pytest importable:
    python -m pytest -q tests/test_tail_drop.py
For the manifest part, RWR_DATA_TOOL_NEW / RWR_DATA_TOOL_OLD may point at rwr_il's scripts/rwr_data.py with and
without the tail_s column; each test is skipped without its tool.
"""
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


@pytest.fixture(scope="module")
def S():
    ws = Path(tempfile.mkdtemp(prefix="ape_tail_ws_"))
    (ws / "data" / "raw" / "syn_test").mkdir(parents=True)
    os.environ.update(RWR_WS=str(ws), APE_SETTINGS_FILE=str(ws / "ape_settings.json"),
                      APE_START_POSE_FILE=str(ws / "start_pose.json"), APE_CENTER_ADJUST_FILE=str(ws / "center.json"))
    sys.argv = ["server.py"]
    import server
    server.operate.dataset = "syn_test"
    server.bg.wake = lambda: None
    server.bg.suspend_now = lambda: None
    server.registered = []
    server.station.register = lambda session, labels, **kw: server.registered.append(kw) or ""
    server.monitor = fake_monitor(server)
    return server


def fake_monitor(S):
    """The real RosMonitor without its ROS thread: every service answers, calls are logged with their time."""
    class Fake(S.RosMonitor):
        def __init__(self):
            real_thread = S.threading.Thread
            S.threading.Thread = lambda *a, **k: type("NoThread", (), {"start": lambda self: None})()
            try:
                super().__init__()
            finally:
                S.threading.Thread = real_thread
            self.calls = []
            self.arm_pos, self.arm_stamp = [0.45, 0.0, 0.40], time.time()

        def ready(self, key):
            return True

        def call(self, key, data=None, timeout=5.0):
            self.calls.append((key, time.time()))
            if key == "rec_save":   # the logger writes the raw file
                (S.RAW / S.operate.dataset / "20261130_120000.h5").write_bytes(b"h5")
            return True, ""

        def info(self):
            return {**super().info(), "robot": {"mode": "ready"}}

        def keys(self):
            return [k for k, _ in self.calls]

        # the arm state streams in continuously on the robot, so its pose is always fresh; a fixed stamp went stale
        # when a slow first move (scipy import on a starved core) started more than 2 s after the test began
        @property
        def arm_stamp(self):
            return time.time()

        @arm_stamp.setter
        def arm_stamp(self, value):
            pass

    return Fake()


def fresh(S):
    S.monitor.calls.clear()
    S.monitor.arm_stamp = time.time()
    S.monitor.move_until = 0.0
    S.operate.rec, S.operate.stop_at, S.operate.stop_info, S.operate.message = "idle", None, None, ""
    S.registered.clear()


def wait_for(pred, seconds=5.0):
    end = time.time() + seconds
    while time.time() < end:
        if pred():
            return True
        time.sleep(0.05)
    return False


def test_default_tail_is_one_action_chunk(S):
    # 2.0 s = T_target 20 at 10 Hz: the tail is only ever action targets, never a training observation
    assert S.STOP_TAIL_S == 2.0 and S.operate.tail_len == 2.0 and S.operate.info()["tail_len"] == 2.0
    assert S.operate.stop_tail is True and S.operate.info()["stop_tail"] is True   # on by default (2026-12-01), still switchable


def test_settings_are_kept(S):
    S.operate.set_after_stop("drop_blue")
    S.operate.set_stop_tail(True)
    saved = json.loads(Path(os.environ["APE_SETTINGS_FILE"]).read_text())
    assert saved["after_stop"] == "drop_blue" and saved["stop_tail"] is True
    with pytest.raises(S.ControlError):
        S.operate.set_after_stop("drop_green")
    S.operate.set_stop_tail(False)
    S.operate.set_after_stop("off")


# Timing checks below compare with times the test measures around each call, not with fixed upper bounds: the
# scheduler may delay any thread by seconds (seen after a container restart, and with the test sharing one core with
# busy loops). What is checked stays the same: the logger is never stopped before the tail is over, a second press
# stops at once, and the recorded times are the real ones.
WAIT_S = 30.0   # wait_for returns as soon as its condition holds; this only bounds a hang


def call_bracketed(fn, *a, **k):
    t0 = time.time()
    out = fn(*a, **k)
    return out, t0, time.time()


def test_stop_without_tail_is_immediate(S):
    fresh(S)
    S.operate.set_stop_tail(False)
    S.operate.rec_start(); time.sleep(0.2)
    note, t0, t1 = call_bracketed(S.operate.rec_stop, colour="red")
    assert note == "" and S.operate.rec == "review"
    assert S.monitor.keys() == ["rec_start", "rec_stop", "pause", "hand_follow", "hand_torque"]
    at = S.operate.stop_info["stop_pressed_at_s"]
    assert S.operate.stop_info["tail_s"] == 0.0 and at >= 0.2 - 0.01
    assert t0 - S.operate.rec_started - 0.01 <= at <= t1 - S.operate.rec_started + 0.01   # the press was during that call
    S.operate.rec_discard()
    assert S.operate.stop_info is None


def test_tail_keeps_recording_then_stops(S):
    fresh(S)
    S.operate.set_stop_tail(True)
    tail = S.operate.tail_len = 3.0
    try:
        S.operate.rec_start(); time.sleep(0.3)
        note, t0, t1 = call_bracketed(S.operate.rec_stop, colour="red")
        info = S.operate.info(); t2 = time.time()
        assert "goes on for 3 s" in note
        if t2 - t0 < tail - 0.1:   # (a starved test thread may only get here after the tail; the rest still holds)
            assert info["rec"] == "recording" and tail - (t2 - t0) - 0.01 <= info["stopping_in"] <= tail
            assert "rec_stop" not in S.monitor.keys() and "pause" not in S.monitor.keys()   # teleop goes on too
            with pytest.raises(S.ControlError):
                S.operate.set_stop_tail(False)                   # not while a tail runs
        assert wait_for(lambda: S.operate.rec == "review", WAIT_S)
        pressed = S.operate.rec_started + S.operate.stop_info["stop_pressed_at_s"]
        assert t0 - 0.01 <= pressed <= t1 + 0.01
        stopped = dict(S.monitor.calls)["rec_stop"]
        assert stopped - pressed >= tail - 0.01                  # never before the tail is over
        recorded = S.operate.stop_info["tail_s"]
        assert recorded >= tail - 0.01 and abs(recorded - (stopped - pressed)) < 0.05   # the recorded tail is the real one
        assert S.monitor.keys()[-3:] == ["pause", "hand_follow", "hand_torque"]   # then teleop pauses
        assert S.operate.info()["tail_s"] == recorded and S.operate.info()["stopping_in"] is None
        # save: the tail goes to the manifest and the meta
        S.operate.rec_save({"colour": "red"})
        assert wait_for(lambda: S.operate.rec == "idle", WAIT_S)
        assert S.registered[-1] == {"tail_s": recorded, "tail_file": "20261130_120000.h5", "columns": None}   # a normal demo: no recovery columns
        meta = json.loads((S.RAW / "syn_test" / "20261130_120000.meta.json").read_text())
        assert meta["stop"]["keep_recording_after_stop"] is True and meta["stop"]["tail_s"] == recorded
        assert S.operate.stop_info is None
    finally:
        S.operate.set_stop_tail(False)
        (S.RAW / "syn_test" / "20261130_120000.h5").unlink(missing_ok=True)


def test_second_press_stops_at_once(S):
    fresh(S)
    S.operate.set_stop_tail(True)
    S.operate.tail_len = 60.0
    try:
        S.operate.rec_start(); time.sleep(0.2)
        _, a0, a1 = call_bracketed(S.operate.rec_stop)
        time.sleep(0.4)
        assert S.operate.rec == "recording"
        note, b0, b1 = call_bracketed(S.operate.rec_stop)
        assert note == "" and S.operate.rec == "review" and S.operate.stop_at is None   # stopped by this call, not later
        assert b0 - a1 - 0.01 <= S.operate.stop_info["tail_s"] <= b1 - a0 + 0.01     # from the first press to the second
        time.sleep(0.2)
        assert S.monitor.keys().count("rec_stop") == 1
        S.operate.rec_discard()
    finally:
        S.operate.set_stop_tail(False)


def test_stop_before_a_controller_restart_skips_the_tail(S):
    fresh(S)
    S.operate.set_stop_tail(True)
    S.operate.tail_len = 60.0
    try:
        S.operate.rec_start()
        S.operate.rec_stop_no_return()
        assert S.operate.rec == "review" and S.operate.stop_info["tail_s"] == 0.0
        S.operate.rec_discard()
    finally:
        S.operate.set_stop_tail(False)


def test_tail_thread_does_nothing_when_the_launch_went_away(S):
    fresh(S)
    S.operate.set_stop_tail(True)
    tail = S.operate.tail_len = 1.0
    try:
        S.operate.rec_start()
        _, t0, _ = call_bracketed(S.operate.rec_stop)
        S.operate.rec, S.operate.stop_at = "idle", None     # what info() does when the logger disappears
        if time.time() - t0 < tail:   # set before the tail ran out (a starved test thread may be later)
            time.sleep(max(0.0, t0 + tail + 0.5 - time.time()))
            assert "rec_stop" not in S.monitor.keys()
    finally:
        S.operate.set_stop_tail(False)


@pytest.mark.parametrize("after,label,want", [
    ("drop_red", "", "move2drop_red"),
    ("drop_yellow", "blue", "move2drop_yellow"),
    ("drop_label", "blue", "move2drop_blue"),
    ("drop_label", "mixed", None),
    ("drop_label", "", None),
    ("center", "red", "move2center"),
])
def test_after_stop_moves(S, after, label, want):
    fresh(S)
    S.operate.set_after_stop(after)
    try:
        S.operate.rec_start()
        note = S.operate.rec_stop(colour=label)
        if want:
            # the first move imports scipy (center_pose): over 4 s with the test on a starved core
            assert wait_for(lambda: want in S.monitor.keys(), WAIT_S), (S.monitor.keys(), S.operate.message)
            keys = S.monitor.keys()
            assert keys.index("rec_stop") < keys.index("pause") < keys.index(want)   # after the recording has stopped
            assert S.monitor.move_what == want.replace("move2drop_", "").replace("move2center", "center pose") + (" drop pose" if "drop" in want else "")
        else:
            time.sleep(0.6)
            assert not [k for k in S.monitor.keys() if k.startswith("move2")]
            assert "the arm stays" in note.lower() and (label or "not set") in note
        S.operate.rec_discard()
    finally:
        S.operate.set_after_stop("off")


def test_drop_buttons_and_pose_info(S):
    fresh(S)
    info = S.operate.info()
    assert set(info["drops"]) == {"red", "blue", "yellow"}
    assert info["drops"]["red"]["position"] == [0.669, 0.039, 0.301]   # the mean release position itself (no raise)
    assert [info["drops"][c]["yaw_deg"] for c in ("red", "blue", "yellow")] == [0.0, 53.1, -16.9]
    note = S.operate.move2drop("yellow")
    assert "yellow drop pose" in note and "move2drop_yellow" in S.monitor.keys()
    with pytest.raises(S.ControlError):
        S.operate.move2drop("green")
    S.monitor.move_until = 0.0
    # the drop pose's orientation: hand horizontal (palm down), turned to the mean release heading
    from scipy.spatial.transform import Rotation
    import numpy as np
    rot = Rotation.from_quat(S.operate.move_check[2])
    assert np.allclose(rot.apply([0, 0, 1]), [0, 0, -1], atol=1e-9)          # palm down: the hand is horizontal
    fwd = rot.apply([1, 0, 0])
    assert abs(np.degrees(np.arctan2(fwd[1], fwd[0])) - (-16.9)) < 1e-6      # yellow heading
    for c, yaw in (("red", 0.0), ("blue", 53.1)):
        f = Rotation.from_quat(S.operate.drop_quat(c)).apply([1, 0, 0])
        assert abs(np.degrees(np.arctan2(f[1], f[0])) - yaw) < 1e-6


def test_http_actions(S):
    from fastapi.testclient import TestClient
    fresh(S)
    c = TestClient(S.app)
    assert c.post("/api/ctl/stop_tail", json={"on": True}).json()["operate"]["stop_tail"] is True
    assert c.post("/api/ctl/after_stop", json={"value": "drop_label"}).json()["operate"]["after_stop"] == "drop_label"
    r = c.post("/api/ctl/move2drop", json={"colour": "blue"})
    assert r.status_code == 200 and "blue drop pose" in r.json()["note"]
    assert c.post("/api/ctl/move2drop", json={"colour": "pink"}).status_code == 409
    c.post("/api/ctl/stop_tail", json={"on": False}); c.post("/api/ctl/after_stop", json={"value": "off"})
    S.monitor.move_until = 0.0


def _station(S, tool, tmp_path):
    import station_data
    os.environ["RWR_DATA_TOOL"] = str(tool)
    try:
        st = station_data.Station(tmp_path, tmp_path / "data")
    finally:
        del os.environ["RWR_DATA_TOOL"]
    (tmp_path / "data" / "raw" / "s90_2026-11-30_test").mkdir(parents=True)
    (tmp_path / "data" / "raw" / "s90_2026-11-30_test" / "20261130_120000.h5").write_bytes(b"x")
    return st


@pytest.mark.skipif(not os.environ.get("RWR_DATA_TOOL_NEW"), reason="RWR_DATA_TOOL_NEW not set")
def test_register_writes_tail_column(S, tmp_path):
    import csv
    st = _station(S, os.environ["RWR_DATA_TOOL_NEW"], tmp_path)
    assert st.register("s90_2026-11-30_test", {"colour": "red"}, tail_s=2.53, tail_file="20261130_120000.h5") == ""
    rows = list(csv.DictReader(open(tmp_path / "data" / "manifest.csv")))
    assert rows[0]["tail_s"] == "2.53" and rows[0]["colour"] == "red"


@pytest.mark.skipif(not os.environ.get("RWR_DATA_TOOL_OLD"), reason="RWR_DATA_TOOL_OLD not set")
def test_register_with_old_rwr_il_still_registers(S, tmp_path):
    import csv
    st = _station(S, os.environ["RWR_DATA_TOOL_OLD"], tmp_path)
    problem = st.register("s90_2026-11-30_test", {"colour": "red"}, tail_s=2.5, tail_file="20261130_120000.h5")
    assert "rwr_il is older" in problem and ".meta.json" in problem
    rows = list(csv.DictReader(open(tmp_path / "data" / "manifest.csv")))
    assert len(rows) == 1 and rows[0]["colour"] == "red" and "tail_s" not in rows[0]
