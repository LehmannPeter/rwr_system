"""Teleop recovery mode (recovery.py and its server wiring), without ROS: the server with a stand-in for its ROS node
and a fake policy whose arm commands end a moment after its stop command, as on the robot.

Run from ape_ui/ with fastapi, httpx and pytest importable:
    python -m pytest -q tests/test_recovery.py
"""
import csv
import json
import os
import sys
import tempfile
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

RUN, CKPT = "20261129-120000_all3_v1_act", "checkpoints/checkpoint_300.pth"
SES = "s95_2026-11-30_rec"


@pytest.fixture(scope="module")
def S():
    ws = Path(tempfile.mkdtemp(prefix="ape_recovery_ws_"))
    (ws / "data" / "raw" / SES).mkdir(parents=True)
    run = ws / "policies" / RUN
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "checkpoint_300.pth").write_bytes(b"x")
    (run / "config.yaml").write_text("dataset_name: all3_v1\n")
    os.environ.update(RWR_WS=str(ws), APE_SETTINGS_FILE=str(ws / "ape_settings.json"), APE_POLICY_DIR=str(ws / "policies"))
    sys.argv = ["server.py"]
    import server
    server.bg.wake = lambda: None
    server.bg.suspend_now = lambda: None
    server.registered = []
    server.station.register = lambda session, labels, **kw: server.registered.append({"labels": labels, **kw}) or ""
    server.monitor = fake_monitor(server)
    server.stcheck.items = lambda: []          # the station check is tested elsewhere; here its files do not exist
    server.disk_free_gb = lambda: 500.0
    return server


class FakePolicy:
    """The inference node as APE sees it: policy_on, and arm commands that end STOP_DELAY s after a stop."""
    STOP_DELAY = 0.15

    def __init__(self):
        self.on, self.stopped_at, self.never_stops = False, None, False

    def commanding(self):
        if self.on:
            return True
        return self.never_stops or (self.stopped_at is not None and time.time() - self.stopped_at < self.STOP_DELAY)


def fake_monitor(S):
    class Fake(S.RosMonitor):
        def __init__(self):
            real = S.threading.Thread
            S.threading.Thread = lambda *a, **k: type("NoThread", (), {"start": lambda self: None})()
            try:
                super().__init__()
            finally:
                S.threading.Thread = real
            self.calls, self.fail, self.unready = [], set(), set()   # fail: the service answers "no"; unready: it is not up
            self.save_delay = 0.0                                     # how long the logger's save takes
            self.policy = FakePolicy()
            self.arm_pos = [0.45, 0.0, 0.40]

        @property
        def arm_stamp(self):   # the arm state streams in continuously
            return time.time()

        @arm_stamp.setter
        def arm_stamp(self, value):
            pass

        def ready(self, key):
            return key not in self.unready

        def call(self, key, data=None, timeout=5.0):
            self.calls.append((key, data, time.time()))
            if key == "rec_save":
                time.sleep(self.save_delay)
                (S.RAW / S.operate.dataset / "20261130_230000.h5").write_bytes(b"h5")
                self.calls.append(("rec_save_done", None, time.time()))
            return (key not in self.fail), ""

        def policy_command(self, text):
            self.calls.append(("policy:" + text, None, time.time()))
            if text == "stop":
                self.policy.on, self.policy.stopped_at = False, time.time()
                S.inference.policy_on = False
            elif text == "start":
                self.policy.on = True
                S.inference.policy_on = True

        @property
        def commands_flowing(self):
            return self.policy.commanding()

        def info(self):
            return {**super().info(), "robot": {"mode": "ready"}}

        def keys(self):
            return [c[0] for c in self.calls]

    return Fake()


@pytest.fixture
def R(S, monkeypatch):
    """Recovery mode with a live recovery launch and a running policy, as after Start policy in card 4."""
    import recovery as rm
    monkeypatch.setattr(type(S.inference), "running", property(lambda self: True))
    monkeypatch.setattr(S.inference, "run", RUN, raising=False)
    monkeypatch.setattr(S.inference, "ckpt", CKPT, raising=False)
    monkeypatch.setattr(S.inference, "preview", False, raising=False)
    monkeypatch.setattr(S.inference, "node_ready", lambda: True)
    m = S.monitor
    m.calls.clear(); m.fail.clear(); m.unready.clear()
    m.save_delay = 0.0
    m.policy = FakePolicy()
    m.stamps["glove"] = [time.time()]
    monkeypatch.setattr(m, "stamps", {**m.stamps, "glove": [time.time() + 3600]})   # always fresh
    S.operate.reset(dataset=SES)
    S.operate.after_stop = "center"            # must be ignored in recovery mode
    S.recovery.launch_started(SES, preview=False)
    S.operate.tail_len = 0.3
    S.recovery.resume_s = 0.4                  # the restart countdown (station setting, default 3 s)
    S.monitor.policy_command("start")          # the policy runs
    S.evals.state, S.evals.current = "running", {"id": "20261130-225900", "end_reason": None}
    S.registered.clear()
    yield S.recovery
    S.evals.state, S.evals.current = "idle", None
    S.recovery.session, S.recovery.phase, S.recovery.resume_s = None, "off", rm.RESUME_S
    S.operate.after_stop = "off"
    S.operate.set_stop_tail(False)
    for f in (S.RAW / SES).glob("20261130_230000*"):
        f.unlink()


def run_watch(S, until, seconds=10.0):
    end = time.time() + seconds
    while time.time() < end:
        S.recovery.watch()
        if until():
            return True
        time.sleep(0.02)
    return False


def test_mode_switches_the_tail_on(S, R):
    assert S.operate.stop_tail is True and R.active and R.phase == "idle"
    R.watch()
    assert R.phase == "policy"


def test_full_cycle(S, R, monkeypatch):
    R.set_failure("dropped_cube", provoked=True)
    started = []
    monkeypatch.setattr(S, "policy_command", lambda action, override=False: (started.append(action), S.monitor.policy_command(action), "")[2])
    R.watch()
    note = R.take_over({"colour": "red", "arena": "a0"})
    m = S.monitor
    assert R.phase == "operator" and "Operator has control" in note
    keys = m.keys()
    # the order: policy stopped, its commands ended, then recording, hand, arm
    i_stop, i_rec, i_hand, i_resume = keys.index("policy:stop"), keys.index("rec_start"), keys.index("hand_follow"), keys.index("resume")
    assert i_stop < i_rec < i_hand < i_resume
    t = {c[0]: c[2] for c in m.calls}
    assert t["rec_start"] - m.policy.stopped_at >= FakePolicy.STOP_DELAY - 0.01   # not before the policy's commands ended
    assert S.evals.current["end_reason"] == "takeover"
    tk = R.takeover
    assert tk["eval_run"] == "20261130-225900" and tk["policy_was_running"] is True and tk["teleop_after_s"] < 1.0
    assert S.operate.rec == "recording"
    # the operator stops: tail, then the logger stops; no after-stop move, fingers stay powered
    S.operate.rec_stop()
    assert run_watch(S, lambda: R.phase in ("saving", "resuming"), 5)
    assert not [k for k in m.keys() if k.startswith("move2")]
    assert ("hand_torque", False) not in [(c[0], c[1]) for c in m.calls[i_resume:]]
    assert run_watch(S, lambda: R.phase == "resuming", 5)
    info = R.info()
    assert info["resume_in"] is not None and 0 <= info["resume_in"] <= 0.4 and "starts again" in info["message"]
    reg = S.registered[-1]
    assert reg["columns"] == {"source": "policy_recovery", "policy": f"{RUN}/checkpoint_300", "eval_run": "20261130-225900",
                              "failure": "dropped_cube;provoked"}
    assert reg["labels"]["description"] == "recovery" and reg["labels"]["colour"] == "red" and reg["tail_s"] >= 0.3
    meta = json.loads((S.RAW / SES / "20261130_230000.meta.json").read_text())
    assert meta["recovery"]["eval_run"] == "20261130-225900" and meta["recovery"]["failure"] == {"label": "dropped_cube", "provoked": True}
    assert meta["recovery"]["policy"] == f"{RUN}/checkpoint_300" and meta["stop"]["tail_s"] >= 0.3
    assert R.last_demo["file"] == "20261130_230000.h5" and R.pending_links[0][0] == "20261130-225900"
    # after the countdown the policy starts again
    assert run_watch(S, lambda: R.phase == "policy", 3)
    assert started == ["start"] and S.inference.policy_on


def _restart_times(S, R, monkeypatch, resume_s, save_s):
    """Take over, stop, let the save take save_s: (logger stop, save end, policy start) times."""
    started = []
    monkeypatch.setattr(S, "policy_command", lambda action, override=False: (started.append(time.time()), S.monitor.policy_command(action), "")[2])
    R.resume_s, S.monitor.save_delay = resume_s, save_s
    R.watch(); R.take_over(); S.operate.rec_stop()
    assert run_watch(S, lambda: R.phase == "policy", 15), (R.phase, R.message)
    t = {c[0]: c[2] for c in S.monitor.calls}
    return t["rec_stop"], t["rec_save_done"], started[0]


def test_countdown_runs_during_the_save(S, R, monkeypatch):
    # countdown 1.0 s, save 0.8 s: in parallel the policy starts about 1.0 s after the logger stopped, not 1.8 s
    stop, saved, start = _restart_times(S, R, monkeypatch, 1.0, 0.8)
    assert start >= stop + 1.0 - 0.02 and start >= saved      # never before the countdown, never before the save
    assert start - stop < 1.6                                    # not one after the other (that would be >= 1.8 s)


def test_a_long_save_ends_the_wait(S, R, monkeypatch):
    # countdown 0.5 s, save 1.2 s: the countdown is over when the save ends, so the policy starts at once
    stop, saved, start = _restart_times(S, R, monkeypatch, 0.5, 1.2)
    assert start >= saved and start - saved < 0.4               # not a second countdown after the save (>= 0.5 s)


def test_zero_countdown_starts_when_saved(S, R, monkeypatch):
    stop, saved, start = _restart_times(S, R, monkeypatch, 0.0, 0.3)
    assert start >= saved and start - saved < 0.4


def test_countdown_shown_during_the_save(S, R, monkeypatch):
    monkeypatch.setattr(S, "policy_command", lambda action, override=False: "")
    R.resume_s, S.monitor.save_delay = 2.0, 1.0
    R.watch(); R.take_over(); S.operate.rec_stop()
    assert run_watch(S, lambda: R.phase == "saving", 5)
    info = R.info()
    assert info["phase"] == "saving" and info["resume_in"] is not None and 1.0 < info["resume_in"] <= 2.0
    assert run_watch(S, lambda: R.phase == "resuming", 5)
    assert 0 < R.info()["resume_in"] < 1.2


def test_cancel_during_the_save(S, R, monkeypatch):
    started = []
    monkeypatch.setattr(S, "policy_command", lambda action, override=False: started.append(action) or "")
    R.resume_s, S.monitor.save_delay = 0.2, 0.8
    R.watch(); R.take_over(); S.operate.rec_stop()
    assert run_watch(S, lambda: R.phase == "saving", 5)
    R.cancel_resume()
    assert R.phase == "saving" and R.info()["resume_in"] is None and "still being saved" in R.message
    assert run_watch(S, lambda: R.phase == "idle", 5)
    time.sleep(0.4); R.watch()
    assert started == [] and R.last_demo["file"] == "20261130_230000.h5" and "cancelled" in R.message   # saved, not restarted


def test_restart_countdown_setting(S, R):
    for bad in (-1, 31, "x"):
        with pytest.raises(S.recovery_mode.RecoveryError):
            R.set_resume_s(bad)
    R.set_resume_s(0)
    assert json.loads(Path(os.environ["APE_SETTINGS_FILE"]).read_text())["recovery"]["resume_s"] == 0.0 and R.info()["resume_s"] == 0.0
    R.set_resume_s(3)


def test_countdown_can_be_cancelled(S, R, monkeypatch):
    started = []
    monkeypatch.setattr(S, "policy_command", lambda action, override=False: started.append(action) or "")
    R.watch(); R.take_over(); S.operate.rec_stop()
    assert run_watch(S, lambda: R.phase == "resuming", 5)
    R.cancel_resume()
    time.sleep(0.6)
    R.watch()
    assert R.phase == "idle" and started == [] and "cancelled" in R.message
    with pytest.raises(Exception):
        R.cancel_resume()


@pytest.mark.parametrize("setup,why", [
    (lambda S: S.monitor.stamps.update(glove=[time.time() - 5]), "no glove data"),
    (lambda S: setattr(S, "disk_free_gb", lambda: 12.0), "12 GB disk space"),
    (lambda S: S.monitor.unready.add("rec_start"), "logger of the recovery launch not up"),
    (lambda S: setattr(S.recovery, "preview", True), "off in preview"),
    (lambda S: setattr(S.stcheck, "items", lambda: [{"level": "confirm", "title": "Hand calibration changed"}]), "station check: Hand calibration changed"),
    (lambda S: setattr(S.operate, "rec", "saving"), "not saved yet"),
])
def test_takeover_refused_before_anything_happens(S, R, monkeypatch, setup, why):
    monkeypatch.setattr(S, "disk_free_gb", S.disk_free_gb)
    monkeypatch.setattr(S.stcheck, "items", S.stcheck.items)
    monkeypatch.setattr(S.monitor, "stamps", dict(S.monitor.stamps))
    monkeypatch.setattr(S.operate, "rec", S.operate.rec)
    setup(S)
    with pytest.raises(S.recovery_mode.RecoveryError, match="No take-over") as exc:
        R.take_over()
    assert why in str(exc.value)
    assert "policy:stop" not in S.monitor.keys() and S.inference.policy_on   # the policy was not touched
    R.preview = False


def test_abort_when_the_policy_commands_do_not_stop(S, R, monkeypatch):
    import recovery as rm
    monkeypatch.setattr(rm, "STOP_WAIT_S", 0.3)
    S.monitor.policy.never_stops = True
    with pytest.raises(rm.RecoveryError, match="Take-over aborted"):
        R.take_over()
    assert R.phase == "aborted" and R.level == "bad"
    assert "did not stop" in R.message and "arm holds its position" in R.message and "nothing was recorded" in R.message
    assert "policy:stop" in S.monitor.keys() and "rec_start" not in S.monitor.keys() and "resume" not in S.monitor.keys()
    assert S.operate.rec == "idle"
    S.monitor.policy.never_stops = False


def test_abort_when_teleop_does_not_resume(S, R):
    S.monitor.fail.add("resume")
    with pytest.raises(S.recovery_mode.RecoveryError, match="arm teleop did not start"):
        R.take_over()
    keys = S.monitor.keys()
    assert "rec_start" in keys and "rec_stop" in keys and S.operate.rec == "idle"   # the started recording was dropped
    assert keys.index("pause") > keys.index("resume")                              # and teleop paused again
    assert R.phase == "aborted" and "nothing was recorded" in R.message
    S.monitor.fail.discard("resume")


def test_finger_settle(S, R):
    with pytest.raises(S.recovery_mode.RecoveryError):
        R.set_settle(5)
    R.set_settle(0.25)
    try:
        R.take_over()
        t = {c[0]: c[2] for c in S.monitor.calls}
        assert t["resume"] - t["hand_follow"] >= 0.24
        saved = json.loads(Path(os.environ["APE_SETTINGS_FILE"]).read_text())["recovery"]
        assert saved["settle_s"] == 0.25
    finally:
        R.set_settle(0)
        S.operate.rec_stop(now=True); S.operate.rec_discard()


def test_guards_while_in_recovery_mode(S, R):
    with pytest.raises(S.ControlError, match="Take over"):
        S.operate.teleop_start()
    with pytest.raises(S.ControlError, match="Take over"):
        S.operate.rec_start()
    R.take_over()
    try:
        S.inference.policy_on = False
        with pytest.raises(S.ControlError, match="operator has control"):
            S.policy_command("start")
    finally:
        S.operate.rec_stop(now=True); S.operate.rec_discard()


def test_launch_stops_during_takeover(S, R, monkeypatch):
    R.take_over()
    monkeypatch.setattr(type(S.inference), "running", property(lambda self: False))
    R.watch()
    assert R.phase == "off" and R.session is None and "unsaved demo is lost" in R.message
    S.operate.rec = "idle"


def test_failure_label_sticky_and_corrected_on_the_last_demo(S, R):
    R.set_failure("stuck")
    assert json.loads(Path(os.environ["APE_SETTINGS_FILE"]).read_text())["recovery"]["failure"] == {"label": "stuck", "provoked": False}
    with pytest.raises(S.recovery_mode.RecoveryError, match="No recovery demo"):
        R.set_failure("collision", apply_to_last=True)
    with pytest.raises(S.recovery_mode.RecoveryError, match="Unknown"):
        R.set_failure("exploded")
    # a saved recovery demo, as rwr_data.py scan and write_meta left it
    stem = "20261130_230000"
    man = S.DATA / "manifest.csv"
    cols = ["session", "file", "colour", "keep", "notes", "tail_s", "source", "policy", "eval_run", "failure"]
    with open(man, "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        w.writerow({"session": SES, "file": stem + ".h5", "colour": "red", "keep": "keep", "source": "policy_recovery", "failure": "stuck"})
    (S.RAW / SES / (stem + ".meta.json")).write_text(json.dumps({"recovery": {"failure": {"label": "stuck", "provoked": False}}}))
    R.last_demo = {"session": SES, "file": stem + ".h5", "eval_run": None, "failure": "stuck"}
    note = R.set_failure("two_cubes_grasped", provoked=True, apply_to_last=True)
    assert "two_cubes_grasped;provoked" in note
    row = list(csv.DictReader(open(man)))[0]
    assert row["failure"] == "two_cubes_grasped;provoked" and row["colour"] == "red" and row["source"] == "policy_recovery"
    meta = json.loads((S.RAW / SES / (stem + ".meta.json")).read_text())
    assert meta["recovery"]["failure"] == {"label": "two_cubes_grasped", "provoked": True}
    man.unlink()


def test_interrupted_run_gets_the_demo_name(S, R, monkeypatch):
    calls = []

    def annotate(trial_id, **fields):
        calls.append(trial_id)
        if len(calls) < 3:
            raise S.EvalError("still being saved")
        return fields
    monkeypatch.setattr(S.evals, "annotate", annotate)
    R.pending_links = [("20261130-225900", "20261130_230000.h5", time.time() + 60)]
    for _ in range(4):
        R.watch()
    assert calls == ["20261130-225900"] * 3 and R.pending_links == []


def test_http(S, R):
    from fastapi.testclient import TestClient
    c = TestClient(S.app)
    st = c.get("/api/status").json()
    assert "recovery" in st["features"] and st["recovery"]["active"] and st["recovery"]["phase"] in ("idle", "policy")
    assert [f["key"] for f in st["recovery"]["failures"]][-3:] == ["two_cubes_grasped", "collision", "other"]
    assert c.post("/api/recovery/failure", json={"label": "nope"}).status_code == 409
    assert c.post("/api/recovery/settle", json={"value": 0.1}).json()["recovery"]["settle_s"] == 0.1
    c.post("/api/recovery/settle", json={"value": 0})
    assert c.post("/api/recovery/resume_s", json={"value": 1.5}).json()["recovery"]["resume_s"] == 1.5
    assert c.post("/api/recovery/resume_s", json={"value": -2}).status_code == 409
    c.post("/api/recovery/resume_s", json={"value": 0.4})
    r = c.post("/api/recovery/takeover", json={"labels": {"colour": "blue"}})
    assert r.status_code == 200 and r.json()["recovery"]["phase"] == "operator"
    assert c.post("/api/inference/stop", json={}).status_code == 409   # the demo would be lost
    S.operate.rec_stop(now=True); S.operate.rec_discard()


def test_launch_arguments(S, monkeypatch):
    """Card 4 with recovery mode ticked: the launch gets the session, the raw folder and no image logging."""
    from fastapi.testclient import TestClient
    monkeypatch.setenv("APE_INFERENCE_TEST_CMD", json.dumps([sys.executable, "-c", "import time; time.sleep(30)"]))   # never a real launch
    c = TestClient(S.app)

    def stop():
        c.post("/api/inference/stop", json={"force": True})
        end = time.time() + 10
        while S.inference.running and time.time() < end:
            time.sleep(0.1)
        assert not S.inference.running

    try:
        monkeypatch.setattr(S, "disk_free_gb", lambda: 10.0)
        r = c.post("/api/inference/start", json={"run": RUN, "ckpt": CKPT, "preview": False, "override": True, "recovery": {"session": SES}})
        assert r.status_code == 409 and "disk space" in r.json()["detail"] and not S.inference.running
        monkeypatch.setattr(S, "disk_free_gb", lambda: 500.0)
        r = c.post("/api/inference/start", json={"run": RUN, "ckpt": CKPT, "preview": True, "recovery": {"session": "bad name!"}})
        assert r.status_code == 400 and not S.inference.running
        r = c.post("/api/inference/start", json={"run": RUN, "ckpt": CKPT, "preview": True, "recovery": {"session": SES}})
        assert r.status_code == 200, r.text
        cmd = S.inference.command
        assert f"recovery_dataset:={SES}" in cmd and f"storage_base_path:={S.RAW}" in cmd and "log_images:=false" in cmd
        assert S.recovery.active and S.recovery.preview and S.operate.dataset == SES and S.operate.stop_tail is True
        assert S.recovery.problems() == ["Take-over is off in preview: the policy does not drive the robot. Start the recovery launch live."]
        stop()
        assert not S.recovery.active
        r = c.post("/api/inference/start", json={"run": RUN, "ckpt": CKPT, "preview": True})   # a normal policy launch
        assert r.status_code == 200, r.text
        assert "recovery_dataset" not in S.inference.command and "log_images" not in S.inference.command and not S.recovery.active
    finally:
        stop()
        S.recovery.session = None
        S.operate.set_stop_tail(False)
