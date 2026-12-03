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
            self.teleop_cmd = False                                   # the teleop node sends arm targets (resumed)
            self.hand_on = False                                      # the retargeter sends hand targets (hand follows)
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
            if key == "hand_follow" and key not in self.fail:
                self.hand_on = bool(data)
            if key == "resume" and key not in self.fail:
                self.teleop_cmd = True
            elif key == "pause":
                self.teleop_cmd = False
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
        def hand_following(self):
            return self.hand_on

        @property
        def commands_flowing(self):
            return self.policy.commanding() or self.teleop_cmd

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
    m.save_delay, m.teleop_cmd, m.hand_on = 0.0, False, False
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
    # the operator stops: tail (the label buttons show; a label chosen now goes in with the save), then the logger stops;
    # no after-stop move, fingers stay powered
    S.operate.rec_stop()
    assert "written when the demo is saved" in R.set_label("dropped_cube", provoked=True)
    assert run_watch(S, lambda: R.phase in ("saving", "resuming"), 5)
    assert not [k for k in m.keys() if k.startswith("move2")]
    assert ("hand_torque", False) not in [(c[0], c[1]) for c in m.calls[i_resume:]]
    assert run_watch(S, lambda: R.phase == "resuming", 5)
    info = R.info()
    assert info["resume_in"] is not None and 0.5 < info["resume_in"] <= 1.0 and "starts again" in info["message"]   # 0.4 s countdown, but 1 s after the save
    reg = S.registered[-1]
    assert reg["columns"] == {"source": "policy_recovery", "policy": f"{RUN}/checkpoint_300", "eval_run": "20261130-225900",
                              "failure": "dropped_cube;provoked"}
    assert reg["labels"]["description"] == "recovery" and reg["labels"]["colour"] == "red" and reg["tail_s"] >= 0.3
    meta = json.loads((S.RAW / SES / "20261130_230000.meta.json").read_text())
    assert meta["recovery"]["eval_run"] == "20261130-225900" and meta["recovery"]["failure"] == {"label": "dropped_cube", "provoked": True}
    assert meta["recovery"]["policy"] == f"{RUN}/checkpoint_300" and meta["stop"]["tail_s"] >= 0.3
    assert R.last_demo["file"] == "20261130_230000.h5" and R.pending_links[0][0] == "20261130-225900"
    assert R.info()["label"] == {"label": "dropped_cube", "provoked": True} and R.info()["label_for"] == "20261130_230000.h5"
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
    # countdown 2.0 s, save 0.8 s: in parallel the policy starts about 2.0 s after the logger stopped, not 2.8 s
    stop, saved, start = _restart_times(S, R, monkeypatch, 2.0, 0.8)
    assert start >= stop + 2.0 - 0.02 and start >= saved + 1.0 - 0.02   # never before the countdown, never < 1 s after the save
    assert start - stop < 2.6                                    # not one after the other (that would be >= 2.8 s)


def test_a_long_save_ends_the_wait(S, R, monkeypatch):
    # countdown 0.5 s, save 1.2 s: the countdown is over when the save ends, so the policy starts after the 1 s warning
    stop, saved, start = _restart_times(S, R, monkeypatch, 0.5, 1.2)
    assert 1.0 - 0.02 <= start - saved < 1.4                     # not a second countdown, only the warning second


def test_zero_countdown_starts_one_second_after_the_save(S, R, monkeypatch):
    stop, saved, start = _restart_times(S, R, monkeypatch, 0.0, 0.3)
    assert 1.0 - 0.02 <= start - saved < 1.4


def test_countdown_shown_during_the_save(S, R, monkeypatch):
    monkeypatch.setattr(S, "policy_command", lambda action, override=False: "")
    R.resume_s, S.monitor.save_delay = 2.0, 1.0
    R.watch(); R.take_over(); S.operate.rec_stop()
    assert run_watch(S, lambda: R.phase == "saving", 5)
    info = R.info()
    assert info["phase"] == "saving" and info["resume_in"] is not None and 1.0 < info["resume_in"] <= 2.0
    assert run_watch(S, lambda: R.phase == "resuming", 5)
    assert 0 < R.info()["resume_in"] <= 1.05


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
    (lambda S: setattr(S, "disk_free_gb", lambda: 3.0), "3 GB disk space"),   # below MIN_FREE_GB (5 GB since 2026-12-03)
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


def _record_labels(S, monkeypatch):
    written = []
    monkeypatch.setattr(S.station, "set_field", lambda session, stem, col, value: written.append(("manifest", stem, col, value)) or "")
    monkeypatch.setattr(S.station, "update_meta", lambda session, stem, path, value: written.append(("meta", stem, path, value)))
    return written


def test_no_label_saves_without_one(S, R, monkeypatch):
    written = _record_labels(S, monkeypatch)
    monkeypatch.setattr(S, "policy_command", lambda action, override=False: "")
    R.watch(); R.take_over(); S.operate.rec_stop()
    assert run_watch(S, lambda: R.phase == "resuming", 5)
    assert S.registered[-1]["columns"]["failure"] == "" and written == []
    assert R.info()["label"] == {"label": "", "provoked": False}


def test_label_chosen_during_the_save_is_written_after_it(S, R, monkeypatch):
    written = _record_labels(S, monkeypatch)
    monkeypatch.setattr(S, "policy_command", lambda action, override=False: "")
    S.monitor.save_delay = 0.8
    R.watch(); R.take_over(); S.operate.rec_stop()
    assert run_watch(S, lambda: R.phase == "saving", 5)
    assert R.info()["label_for"] == "pending"
    R.set_label("two_cubes_grasped", provoked=True)
    assert written == [] and S.registered == []                  # nothing to write into yet
    assert run_watch(S, lambda: R.phase == "resuming" and written, 5)
    assert S.registered[-1]["columns"]["failure"] == ""          # saved without the label ...
    assert written == [("manifest", "20261130_230000", "failure", "two_cubes_grasped;provoked"),
                       ("meta", "20261130_230000", ("recovery", "failure"), {"label": "two_cubes_grasped", "provoked": True})]   # ... then written
    # a correction of the last demo afterwards (until the next take-over)
    R.set_label("collision")
    assert written[-2][3] == "collision" and R.info()["label"] == {"label": "collision", "provoked": False}
    with pytest.raises(S.recovery_mode.RecoveryError, match="Unknown"):
        R.set_label("exploded")


def test_label_is_dropped_when_the_save_fails(S, R, monkeypatch):
    written = _record_labels(S, monkeypatch)
    monkeypatch.setattr(S, "policy_command", lambda action, override=False: "")
    R.last_demo = {"session": SES, "file": "20261130_220000.h5", "eval_run": None, "failure": "", "label": {"label": "", "provoked": False}}
    S.monitor.fail.add("rec_save")
    R.watch(); R.take_over(); S.operate.rec_stop()
    assert run_watch(S, lambda: R.phase == "saving", 5)
    R.set_label("stuck")
    assert run_watch(S, lambda: R.phase == "idle", 5)
    for _ in range(3):
        R.watch()
    assert written == [] and "not saved" in R.message            # the older demo did not get it


def test_label_correction_writes_manifest_and_meta(S, R):
    with pytest.raises(S.recovery_mode.RecoveryError, match="No recovery demo"):
        R.set_label("collision")
    stem = "20261130_230000"
    man = S.DATA / "manifest.csv"
    cols = ["session", "file", "colour", "keep", "notes", "tail_s", "source", "policy", "eval_run", "failure"]
    with open(man, "w", newline="") as f:
        w = csv.DictWriter(f, cols); w.writeheader()
        w.writerow({"session": SES, "file": stem + ".h5", "colour": "red", "keep": "keep", "source": "policy_recovery", "failure": ""})
    (S.RAW / SES / (stem + ".meta.json")).write_text(json.dumps({"recovery": {"failure": None}}))
    R.last_demo = {"session": SES, "file": stem + ".h5", "eval_run": None, "failure": "", "label": {"label": "", "provoked": False}}
    note = R.set_label("two_cubes_grasped", provoked=True)
    assert "two_cubes_grasped;provoked" in note
    row = list(csv.DictReader(open(man)))[0]
    assert row["failure"] == "two_cubes_grasped;provoked" and row["colour"] == "red" and row["source"] == "policy_recovery"
    meta = json.loads((S.RAW / SES / (stem + ".meta.json")).read_text())
    assert meta["recovery"]["failure"] == {"label": "two_cubes_grasped", "provoked": True}
    man.unlink()


def test_cue_state_follows_who_drives(S, R, monkeypatch):
    """What the page's sounds follow: teleop only when the glove drives; the restart time only once it is fixed."""
    monkeypatch.setattr(S, "policy_command", lambda action, override=False: "")
    R.watch()
    c = S.cue_state()
    assert c["teleop"] is False and c["rec"] == "idle" and c["restart_in"] is None   # the policy's commands are not teleop
    R.take_over()
    assert S.cue_state()["teleop"] is True and S.cue_state()["rec"] == "recording"
    S.operate.tail_len = 1.0
    S.operate.rec_stop()
    assert S.cue_state()["tail"] is True and S.cue_state()["teleop"] is True           # teleop goes on during the tail
    assert run_watch(S, lambda: R.phase in ("saving", "resuming"), 5)
    c = S.cue_state()
    assert c["teleop"] is False and c["rec"] != "recording" and c["tail"] is False
    assert run_watch(S, lambda: R.phase == "resuming", 5)
    c = S.cue_state()
    assert c["restart_in"] is not None and 0 < c["restart_in"] <= 1.0 and c["restart_key"]


def test_cue_state_without_a_policy(S, monkeypatch):
    monkeypatch.setattr(type(S.inference), "running", property(lambda self: False))
    S.monitor.policy = FakePolicy()
    S.monitor.teleop_cmd = False
    assert S.cue_state()["teleop"] is False
    S.monitor.teleop_cmd = True                                    # normal data collection: teleop runs
    assert S.cue_state()["teleop"] is True
    S.monitor.move_until = time.time() + 5                          # a smooth move to a pose is not teleop
    assert S.cue_state()["teleop"] is False
    S.monitor.move_until, S.monitor.teleop_cmd = 0.0, False


def _sample_cues(S, run, seconds):
    """Run run() while sampling cue_state()["teleop"] every 20 ms: [(time, teleop)]."""
    import threading
    samples, done = [], threading.Event()

    def sampler():
        while not done.is_set():
            samples.append((time.time(), S.cue_state()["teleop"]))
            time.sleep(0.02)
    th = threading.Thread(target=sampler, daemon=True); th.start()
    try:
        run()
        time.sleep(seconds)
    finally:
        done.set(); th.join()
    return samples


def test_rising_cue_comes_after_the_finger_settle_of_a_recording(S, monkeypatch):
    """Start teleop + recording: the fingers follow first (settle), the arm after; "you can move now" = the arm."""
    monkeypatch.setattr(type(S.inference), "running", property(lambda self: False))
    monkeypatch.setattr(S, "HAND_SETTLE_S", 0.4)
    m = S.monitor
    m.calls.clear(); m.fail.clear(); m.unready.clear()
    m.policy, m.teleop_cmd, m.hand_on = FakePolicy(), False, False
    S.operate.reset(dataset=SES)
    S.operate.stop_tail = False
    samples = _sample_cues(S, lambda: S.operate.teleop_start(record=True), 0.2)
    t = {c[0]: c[2] for c in m.calls}
    assert t["resume"] - t["hand_follow"] >= 0.39                       # the settle happened
    during_settle = [v for ts, v in samples if t["hand_follow"] + 0.05 < ts < t["resume"] - 0.02]
    assert during_settle and not any(during_settle)                      # fingers already follow: still silent
    assert any(v for ts, v in samples if ts > t["resume"])               # the arm follows: rising cue
    S.operate.rec_stop(); S.operate.rec_discard(); S.operate.teleop_pause()
    assert S.cue_state()["teleop"] is False


def test_rising_cue_comes_after_the_finger_settle_of_a_take_over(S, R):
    R.set_settle(0.3)
    try:
        R.watch()
        samples = _sample_cues(S, R.take_over, 0.2)
        t = {c[0]: c[2] for c in S.monitor.calls}
        during_settle = [v for ts, v in samples if t["hand_follow"] + 0.05 < ts < t["resume"] - 0.02]
        assert during_settle and not any(during_settle)
        assert any(v for ts, v in samples if ts > t["resume"])
    finally:
        R.set_settle(0)
        S.operate.rec_stop(now=True); S.operate.rec_discard()


def test_hand_only_launch_cues_on_the_hand(S, monkeypatch):
    monkeypatch.setattr(type(S.inference), "running", property(lambda self: False))
    m = S.monitor
    m.unready = {"resume"}                                                # no arm teleop node
    m.policy, m.teleop_cmd, m.hand_on = FakePolicy(), False, False
    assert S.cue_state()["teleop"] is False
    m.hand_on = True
    assert S.cue_state()["teleop"] is True
    m.unready, m.hand_on = set(), False


def test_start_buttons_tick_first():
    """The page plays the soft tick when a start is pressed (hold still), before it asks the server."""
    import re
    html = (HERE.parent / "static" / "index.html").read_text()
    for call in ("ctl('teleop_start');", "ctl('teleop_start_rec');", "rcPost('takeover'"):
        at = html.index(call)
        before = html[html.rindex("\n", 0, html.rindex("\n", 0, at)):at]
        assert "play('tick')" in before, call
    presses = [l for l in html.splitlines() if "onclick" in l and "snd-toggle" not in l]   # the toggle plays it as a sound check
    assert not [l for l in presses if "play('rise')" in l]               # the rising beep never comes from a press


def test_only_space_takes_over():
    """Take over and give back by keyboard: Space only (since 2026-12-03; a button only before). Exactly one keydown
    handler reaches the take-over, it acts on e.code Space, ignores held keys and text fields, and Esc only cancels the
    restart."""
    import re
    html = (HERE.parent / "static" / "index.html").read_text()
    handlers = [m.start() for m in re.finditer(r"addEventListener\('keydown'", html)]
    assert handlers
    bodies = [html[at:html.index("\n});", at)] for at in handlers]
    takeover = [b for b in bodies if "rcTakeOver" in b]
    assert len(takeover) == 1
    b = takeover[0]
    assert "e.code === 'Space'" in b and "e.repeat" in b and "rcTyping(e)" in b and "RC.preview" in "".join(html.split("const rcKeys")[1:2])
    assert b.index("e.code === 'Space'") < b.index("rcTakeOver") < b.index("e.key === 'Escape'")
    assert "cancel_resume" in b.split("e.key === 'Escape'")[1] and "rcTakeOver" not in b.split("e.key === 'Escape'")[1]
    assert "'t'" not in b and "Take over (T)" not in html and "Take over (Space)" in html


SOUND_CASES = [
    # (sequence of cue states, sounds expected)
    ("teleop starts and stops (no recording)",
     [dict(teleop=False, rec="idle"), dict(teleop=True, rec="idle"), dict(teleop=True, rec="idle"),
      dict(teleop=False, rec="idle"), dict(teleop=False, rec="idle")], ["rise", "fall"]),
    ("one flickering sample is silent",
     [dict(teleop=False, rec="idle"), dict(teleop=True, rec="idle"), dict(teleop=False, rec="idle"), dict(teleop=False, rec="idle")], []),
    ("demo with a tail",
     [dict(teleop=True, rec="idle"), dict(teleop=True, rec="recording"), dict(teleop=True, rec="recording", tail=True),
      dict(teleop=False, rec="review"), dict(teleop=False, rec="review")], ["short", "double", "fall"]),
    ("demo stopped at once",
     [dict(teleop=True, rec="recording"), dict(teleop=False, rec="review"), dict(teleop=False, rec="review")], ["double", "fall"]),
    ("policy restart warning, once per restart",
     [dict(restart_in=2.0, restart_key=5.0), dict(restart_in=1.4, restart_key=5.0), dict(restart_in=0.95, restart_key=5.0),
      dict(restart_in=0.5, restart_key=5.0), dict(restart_in=0.9, restart_key=9.0)], ["warn", "warn"]),
]


@pytest.mark.parametrize("name,seq,want", SOUND_CASES, ids=[c[0] for c in SOUND_CASES])
def test_page_sound_cues(name, seq, want):
    """The page's cueCheck (static/index.html) in QuickJS, with play() recording the sounds."""
    quickjs = pytest.importorskip("quickjs")
    import re
    html = (HERE.parent / "static" / "index.html").read_text()
    js = [x for x in re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, re.S) if x.strip()][-1]
    fn = js[js.index("let CUE = null;"):js.index("(function liveStream()")]
    ctx = quickjs.Context()
    ctx.eval("var PLAYED = []; function play(n) { PLAYED.push(n); }\n" + fn)
    for c in seq:
        full = {"teleop": False, "rec": "idle", "tail": False, "restart_in": None, "restart_key": None, **c}
        ctx.eval(f"cueCheck({json.dumps(full)})")
    assert json.loads(ctx.eval("JSON.stringify(PLAYED)")) == want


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
    assert c.post("/api/recovery/label", json={"label": "nope"}).status_code == 409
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
        monkeypatch.setattr(S, "disk_free_gb", lambda: 3.0)   # below MIN_FREE_GB (5 GB since 2026-12-03)
        monkeypatch.setattr(S, "external_launches", lambda own: [])   # the station's own launches are not this test's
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
