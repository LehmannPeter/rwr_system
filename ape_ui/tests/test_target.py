"""Target panel (bonus 2.3) without ROS: target.py on its own, then the server with a stand-in for its ROS node.

Run from ape_ui/ with fastapi, httpx and pytest importable:
    python -m pytest -q tests/test_target.py
"""
import json
import os
import random
import sys
import tempfile
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from target import Target, TargetError  # noqa: E402


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(tmp_path, **saved):
    f = tmp_path / "settings.json"
    if saved:
        f.write_text(json.dumps(saved))
    return Target(f, rng=random.Random(3), clock=Clock()), f


# -- target.py ---------------------------------------------------------------------------------
def test_off_by_default_publishes_nothing(tmp_path):
    t, _ = make(tmp_path)
    assert not t.enabled and t.message() is None
    t.check_can_record()   # off: recording is never blocked
    t.recording_started(1000.0)
    t.recording_stopped()
    assert t.meta() is None
    with pytest.raises(TargetError):
        t.set("red")


def test_on_random_picks_and_keeps_settings(tmp_path):
    t, f = make(tmp_path, after_stop="center")
    t.set_enabled(True)
    assert t.message() in ("red", "blue", "yellow")
    saved = json.loads(f.read_text())
    assert saved["after_stop"] == "center"   # other settings stay
    assert saved["target"] == {"enabled": True, "mode": "random", "present": ["red", "blue", "yellow"], "auto": False}
    t2 = Target(f)
    assert t2.enabled and t2.message() in ("red", "blue", "yellow")   # random: a target right away after restart


def test_random_is_balanced_and_only_uses_colours_in_arena(tmp_path):
    t, _ = make(tmp_path)
    t.set_enabled(True)
    t.set_present(["red", "yellow"])
    seen = []
    for _ in range(300):
        t.next()
        seen.append(t.colour)
    assert set(seen) == {"red", "yellow"}
    assert abs(seen.count("red") - seen.count("yellow")) <= 2
    assert max(t.counts[c] for c in ("red", "yellow")) - min(t.counts[c] for c in ("red", "yellow")) <= 2
    with pytest.raises(TargetError):
        t.set_present([])


def test_manual_needs_a_target_before_recording(tmp_path):
    t, _ = make(tmp_path)
    t.set_mode("manual")
    t.set_enabled(True)
    assert t.message() is None
    with pytest.raises(TargetError):
        t.check_can_record()
    t.set("blue")
    t.check_can_record()
    t.demo_finished()
    assert t.colour == "blue"   # manual: stays after a demo


def test_recording_log_and_meta(tmp_path):
    t, _ = make(tmp_path)
    t.set_mode("manual")
    t.set_enabled(True)
    t.set("red")
    t.recording_started(1000.0)
    t.clock.t = 1012.34
    t.set("yellow", hand=0.1)
    t.clock.t = 1030.0
    t.next(hand=0.8)
    with pytest.raises(TargetError):
        t.set_enabled(False, recording=True)
    t.recording_stopped()
    m = t.meta()
    assert m["topic"] == "/task_description" and m["classes"] == ["red", "blue", "yellow"]
    assert [c["source"] for c in m["changes"]] == ["start", "manual", "random"]
    assert m["changes"][0] == {"t": 0.0, "colour": "red", "source": "start"}
    assert m["changes"][1] == {"t": 12.34, "colour": "yellow", "source": "manual", "hand_closed": 0.1}
    assert m["changes"][2]["t"] == 30.0 and m["changes"][2]["hand_closed"] == 0.8
    t.set("blue")   # after the stop: not part of that demo
    assert len(t.meta()["changes"]) == 3
    t.demo_finished()
    assert t.meta() is None


def test_random_new_pick_after_each_demo(tmp_path):
    t, _ = make(tmp_path)
    t.set_enabled(True)
    picks = set()
    for _ in range(30):
        t.recording_started(t.clock())
        t.recording_stopped()
        t.demo_finished()
        picks.add(t.colour)
    assert picks == {"red", "blue", "yellow"}


def test_changes_are_announced(tmp_path):
    t, _ = make(tmp_path)
    calls = []
    t.on_change = lambda: calls.append(t.message())
    t.set_enabled(True)
    t.set("blue")
    t.set_enabled(False)
    assert calls[-2:] == ["blue", None]


# -- the server, with a stand-in for its ROS node ------------------------------------------------
@pytest.fixture(scope="module")
def S():
    ws = Path(tempfile.mkdtemp(prefix="ape_target_ws_"))
    (ws / "data" / "raw" / "syn_test").mkdir(parents=True)
    run = ws / "policies" / "20261128-000000_cmd_v1"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best_model.pth").write_bytes(b"x")
    (run / "config.yaml").write_text("dataset_name: cmd_v1\ntask_command:\n  enabled: true\n  classes: [red, blue, yellow]\n")
    plain = ws / "policies" / "20261128-000001_plain_v1"
    (plain / "checkpoints").mkdir(parents=True)
    (plain / "checkpoints" / "best_model.pth").write_bytes(b"x")
    (plain / "config.yaml").write_text("dataset_name: plain_v1\n")
    os.environ.update(RWR_WS=str(ws), APE_SETTINGS_FILE=str(ws / "ape_settings.json"))
    sys.argv = ["server.py"]
    import server
    server.operate.dataset = "syn_test"
    server.operate.stop_tail = False   # tail on by default since 2026-12-01; these tests stop and save at once
    server.bg.wake = lambda: None
    server.bg.suspend_now = lambda: None
    server.station.register = lambda session, labels, **kw: ""
    server.WS = ws
    return server


def FakeMonitor(S):
    """The real RosMonitor without its ROS thread: services that answer, a publisher that records."""
    class Fake(S.RosMonitor):
        def __init__(self):
            real_thread = S.threading.Thread
            S.threading.Thread = lambda *a, **k: type("NoThread", (), {"start": lambda self: None})()
            try:
                super().__init__()
            finally:
                S.threading.Thread = real_thread
            self.published, self.calls = [], []

        def ready(self, key):
            return True

        def call(self, key, data=None, timeout=5.0):
            self.calls.append(key)
            if key == "rec_save":   # the logger writes the raw file
                (S.RAW / S.operate.dataset / "20261128_120000.h5").write_bytes(b"h5")
            return True, ""

        def publish_target(self):
            self.published.append(S.target.message())

        def info(self):
            return {**super().info(), "robot": {"mode": "ready"}}

    return Fake()


def test_server_flow(S, tmp_path):
    from fastapi.testclient import TestClient
    import time
    S.monitor = FakeMonitor(S)
    c = TestClient(S.app)   # no lifespan: the real ROS node is not started
    post = lambda path, body=None: c.post(path, json=body or {})

    st = c.get("/api/status").json()
    assert "target" in st["features"] and st["operate"]["target"]["enabled"] is False

    # off: recording works as before, nothing published, no task_command in the meta
    S.operate.rec_start(); S.operate.rec_stop()
    assert S.monitor.published == []
    S.operate.rec_save({"colour": "red"}); time.sleep(0.5)
    meta = json.loads((S.RAW / "syn_test" / "20261128_120000.meta.json").read_text())
    assert "task_command" not in meta
    (S.RAW / "syn_test" / "20261128_120000.h5").unlink()

    # on, manual, no target: recording is refused
    assert post("/api/target/mode", {"value": "manual"}).status_code == 200
    r = post("/api/target/on", {"on": True}); assert r.status_code == 200
    assert r.json()["target"]["colour"] is None
    with pytest.raises(S.ControlError, match="no target"):
        S.operate.rec_start()
    with pytest.raises(S.ControlError, match="no target"):
        S.operate.teleop_start(record=True)
    assert post("/api/target/set", {"colour": "green"}).status_code == 409

    # set, record, change twice, stop, save
    post("/api/target/set", {"colour": "blue", "hand_closed": 0.05})
    assert S.monitor.published[-1] == "blue"
    S.operate.rec_start()
    assert post("/api/target/on", {"on": False}).status_code == 409   # not during a recording
    time.sleep(0.3)
    post("/api/target/set", {"colour": "yellow", "hand_closed": 0.7})
    post("/api/target/next", {"hand_closed": 0.02})
    info = c.get("/api/status").json()["operate"]["target"]
    assert info["changes"] == 2 and [e["source"] for e in info["log"]] == ["start", "manual", "random"]
    S.operate.rec_stop()
    S.operate.rec_save({"colour": "mixed"}); time.sleep(0.5)
    meta = json.loads((S.RAW / "syn_test" / "20261128_120000.meta.json").read_text())
    tc = meta["task_command"]
    assert [e["colour"] for e in tc["changes"]][:2] == ["blue", "yellow"]
    assert tc["changes"][1]["hand_closed"] == 0.7 and tc["changes"][1]["t"] >= 0.3
    assert tc["mode"] == "manual" and tc["topic"] == "/task_description"

    # settings: after_stop and target live side by side in one file
    S.operate.set_after_stop("center")
    saved = json.loads(Path(os.environ["APE_SETTINGS_FILE"]).read_text())
    assert saved["after_stop"] == "center" and saved["target"]["enabled"] is True

    # policy start: a policy trained with the command needs the panel on with a target
    assert S.policy_uses_target("20261128-000000_cmd_v1") is True
    assert S.policy_uses_target("20261128-000001_plain_v1") is False
    runs = {r["name"]: r for r in c.get("/api/policies").json().get("runs", [])}
    assert runs["20261128-000000_cmd_v1"]["task_command"] is True
    post("/api/target/on", {"on": False})
    assert S.target.message() is None


def test_policy_start_refused_without_target(S, monkeypatch):
    S.monitor = FakeMonitor(S)
    inf = S.inference
    monkeypatch.setattr(type(inf), "running", property(lambda self: True))
    monkeypatch.setattr(inf, "node_ready", lambda: True)
    monkeypatch.setattr(inf, "run", "20261128-000000_cmd_v1", raising=False)
    monkeypatch.setattr(inf, "preview", True, raising=False)
    sent = []
    S.monitor.policy_command = sent.append
    S.target.set_enabled(False)
    with pytest.raises(S.ControlError, match="target-colour command"):
        S.policy_command("start")
    assert sent == []
    S.target.set_enabled(True)
    S.target.set("red")

    class PastTargetCheck(Exception):
        pass

    def stop_here():
        raise PastTargetCheck()
    monkeypatch.setattr(S, "_live_state", stop_here)   # the next step after the target check: the station checks
    with pytest.raises(PastTargetCheck):
        S.policy_command("start")
    monkeypatch.setattr(inf, "run", "20261128-000001_plain_v1", raising=False)
    S.target.set_enabled(False)
    with pytest.raises(PastTargetCheck):   # a policy without the command starts with the panel off
        S.policy_command("start")
    S.target.set_enabled(False)
