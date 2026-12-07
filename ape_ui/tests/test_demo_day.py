"""Demo day card (demo_day.py and its server part) without ROS or a robot.

Run from ape_ui/ (a ROS pytest plugin otherwise imports every file in tests/):
    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_demo_day.py
Use ROS_DOMAIN_ID=181 and APE_ARCHIVE_HOST=ape-test-no-such-host (see tests/test_colour_switch.py). The server test
starts tests/mock_inference_stdin.py instead of the policy launch and a sleeping Python process instead of the relay;
the moves are replaced, so no arm node starts."""
import json
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import demo_day as D  # noqa: E402


class Clock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t


def fresh(tmp_path, clock=None):
    return D.DemoDay(tmp_path / "demo.json", clock=clock or Clock())


def test_settings_validate_and_persist(tmp_path):
    d = fresh(tmp_path)
    assert not d.on and d.subtask == "2.2" and d.controller == "multipanda"
    d.set({"on": True, "subtask": "2.1", "controller": "impedance", "margin_s": 2,
           "preset": {"run": "A", "ckpt": "checkpoints/best_model.pth", "red_run": "R", "red_ckpt": "x", "start_pose": "drop_red"}})
    assert d.preset("2.1") == {"run": "A", "ckpt": "checkpoints/best_model.pth", "red_run": "", "red_ckpt": "", "blue_run": "", "blue_ckpt": "",
                               "yellow_run": "", "yellow_ckpt": "", "start_pose": "drop_red"}   # no switch outside 2.2
    d.set({"preset": {"subtask": "2.1", "blue_run": "B", "blue_ckpt": "x", "yellow_run": "Y", "yellow_ckpt": "y"}})
    assert d.preset("2.1")["blue_run"] == d.preset("2.1")["yellow_ckpt"] == ""
    d.set({"preset": {"subtask": "2.2", "run": "B", "red_run": "R", "red_ckpt": "c"}})
    assert d.preset("2.2")["red_run"] == "R"
    d.set({"preset": {"subtask": "2.2", "blue_run": "Bl", "blue_ckpt": "b", "yellow_run": "Ye", "yellow_ckpt": "y"}})
    assert (d.preset("2.2")["blue_run"], d.preset("2.2")["yellow_ckpt"], d.preset("2.2")["red_run"]) == ("Bl", "y", "R")
    assert d.grasp_reset == 0 and d.info()["grasp_reset"] == 0   # the failed-grasp check is off unless chosen
    d.set({"grasp_reset": "3"})
    for bad in ({"subtask": "9"}, {"controller": "x"}, {"margin_s": 99}, {"max_run_s": 1}, {"preset": {"start_pose": "moon"}},
                {"grasp_reset": 1}, {"grasp_reset": 7}, {"grasp_reset": "x"}):
        with pytest.raises(D.DemoError):
            d.set(bad)
    e = fresh(tmp_path)   # read back
    assert (e.on, e.subtask, e.controller, e.margin_s) == (True, "2.1", "impedance", 2.0)
    assert e.grasp_reset == 3
    e.set({"grasp_reset": 0})
    assert fresh(tmp_path).grasp_reset == 0
    assert e.preset("2.1")["start_pose"] == "drop_red" and e.preset("2.2")["run"] == "B"


def test_run_ta_window_auto_stop_and_median(tmp_path):
    clk = Clock()
    d = fresh(tmp_path, clk)
    d.set({"on": True, "subtask": "2.2", "margin_s": 3})
    d.begin("T1", clk.t, "Ohm", "ck", {"colour": "red", "policy": "red"})
    with pytest.raises(D.DemoError):
        d.begin("T2", clk.t, "Ohm", "ck")
    with pytest.raises(D.DemoError):
        d.set({"subtask": "2.1"})   # not during a run
    clk.t += 8.0
    assert d.stop_due() == ""
    assert d.ta_clock() == 8.0
    clk.t += 30.0
    assert d.stop_due() == ""   # 30 s after the mark, the margin still runs
    clk.t += 3.0
    assert "TA clock" in d.stop_due()
    i = d.info(live_placed=[5.0, 12.0, 30.0])
    assert i["current"]["counted"] == 2 and i["current"]["n"] == 1   # 5.0 was before the TA clock
    e = d.finish([5.0, 12.0, 30.0, 39.0], "stopped by APE")
    assert e["ended_s"] == 41.0 and d.current is None
    assert d.counted(e) == 2 and d.median("2.2") == 2   # 39.0 is after the TA's 30 s
    assert d.stop_due() == ""
    # without a TA mark: the window is the first 30 s, and the longest run stops it
    d.begin("T2", clk.t, "Ohm", "ck")
    clk.t += d.max_run_s
    assert "longest run" in d.stop_due()
    d.finish([1.0, 29.0, 31.0], "x")
    assert d.counted(d.runs["2.2"][1]) == 2
    d.begin("T3", clk.t, "Ohm", "ck")
    d.finish([], "x")
    assert d.median("2.2") == 2
    d.edit("2.2", 3, {"official": "5", "note": "TA counted the cube that was in the air"})
    assert d.score(d.runs["2.2"][2]) == 5 and d.median("2.2") == 2
    d.edit("2.2", 2, {"official": ""})
    with pytest.raises(D.DemoError):
        d.edit("2.2", 2, {"official": "abc"})
    with pytest.raises(D.DemoError):
        d.edit("2.2", 9, {"note": "x"})
    # removed runs and earlier series stay in the archive, numbers move up
    d.remove("2.2", 1)
    assert [e["n"] for e in d.runs["2.2"]] == [1, 2] and d.runs["2.2"][0]["trial"] == "T2" and len(d.archived) == 1
    d.new_series("2.2")
    assert d.runs["2.2"] == [] and len(d.archived) == 3 and d.median("2.2") is None
    assert len(json.loads((tmp_path / "demo.json").read_text())["archived"]) == 3


def test_meta_counts_the_next_run(tmp_path):
    d = fresh(tmp_path)
    d.set({"subtask": "2.1", "preset": {"start_pose": "drop_red"}})
    assert d.meta() == {"subtask": "2.1", "run_number": 1, "controller": "multipanda", "start_pose": "drop_red"}
    d.begin("T", 1.0, "A", "c")
    d.finish([], "x")
    assert d.meta()["run_number"] == 2


# -- the server -------------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def S():
    pytest.importorskip("fastapi")
    ws = Path(tempfile.mkdtemp(prefix="ape_demo_ws_"))
    for run in ("20261204-100000_red_act", "20261204-110000_all3_act"):
        (ws / "policies" / run / "checkpoints").mkdir(parents=True)
        (ws / "policies" / run / "checkpoints" / "best_model.pth").write_bytes(b"not a real checkpoint")
        (ws / "policies" / run / "config.yaml").write_text("dataset_name: x\nalgo_cfg:\n  _target_: srl_il.algo.act.ACTPolicyTrainer\n")
    os.environ.update(RWR_WS=str(ws), APE_SETTINGS_FILE=str(ws / "ape_settings.json"),
                      APE_INFERENCE_TEST_CMD=json.dumps([sys.executable, str(HERE / "mock_inference_stdin.py")]),
                      APE_RELAY_TEST_CMD=json.dumps([sys.executable, "-c", "import time; print('relay stand-in', flush=True); time.sleep(600)"]))
    os.environ.pop("APE_POLICY_DIR", None)
    sys.argv = ["server.py"]
    import server
    server.external_launches = lambda own: []
    return server


def test_server_flow(S):
    from fastapi.testclient import TestClient

    from test_colour_switch import arena
    img = np.ascontiguousarray(arena("red"))   # the drawn arena with a red cube on the floor (960x540)
    state = {"feed": True, "robot": True}

    def feed():   # what the ROS callbacks do: workspace images, robot state (multipanda) or only the arm pose (impedance)
        while state["feed"]:
            m = S.monitor
            if m is not None:
                if state["robot"]:
                    m.robot, m.robot_stamp, m.checks = {"mode": "ready", "mode_id": 2, "success_rate": 1.0, "current_errors": [], "last_motion_errors": []}, time.time(), {"controller_listening": 1}
                else:
                    m.robot, m.robot_stamp, m.checks = None, 0.0, {}
                m.arm_pos, m.arm_stamp = (0.45, 0.0, 0.40), time.time()
                m.frames["oakd_front_view"] = (time.time(), types.SimpleNamespace(height=540, width=960, step=960 * 3, encoding="bgr8", data=img.tobytes()))
            time.sleep(0.1)

    moves = []
    S.operate.move2center = lambda: moves.append("center") or "Moving to the center pose."
    S.operate.move2drop = lambda colour: moves.append("drop_" + colour) or f"Moving to the {colour} drop pose."
    red, all3 = ("20261204-100000_red_act", "checkpoints/best_model.pth"), ("20261204-110000_all3_act", "checkpoints/best_model.pth")
    with TestClient(S.app) as c:
        S.monitor.policy_command = lambda text: S.inference.write(text.encode() + b"\n")
        S.inference.node_ready = lambda: True
        threading.Thread(target=feed, daemon=True).start()
        post = lambda path, body=None: c.post(path, json=body or {})
        st = lambda: c.get("/api/status").json()

        def wait(cond, seconds=15):
            end = time.time() + seconds
            while time.time() < end:
                if cond():
                    return True
                time.sleep(0.1)
            return False

        try:
            s = st()
            assert "demo" in s["features"] and s["demo"]["on"] is False and s["demo"]["preflight"] == []
            assert post("/api/demo/start").status_code == 409   # demo mode off
            r = post("/api/demo/settings", {"on": True, "subtask": "2.2", "preset": {"subtask": "2.2", "run": all3[0], "ckpt": all3[1], "red_run": red[0], "red_ckpt": red[1]}})
            assert r.status_code == 200 and r.json()["on"]
            assert S._background_paused() == "demo day mode is on"
            pre = {i["title"]: i for i in st()["demo"]["preflight"]}
            assert pre["Policy launch"]["status"] == "bad" and pre["Controller"]["status"] == "ok"

            # the card launches through the usual route; failed checks do not block it (override)
            r = post("/api/inference/start", {"run": all3[0], "ckpt": all3[1], "red_run": red[0], "red_ckpt": red[1], "preview": False, "override": True})
            assert r.status_code == 200, r.text
            assert wait(lambda: {i["title"]: i for i in st()["demo"]["preflight"]}["Policy launch"]["status"] == "ok")
            assert post("/api/demo/move", {"where": "drop_red"}).status_code == 200 and moves == ["drop_red"]
            assert post("/api/demo/move", {"where": "moon"}).status_code == 409

            # a station-check item that blocks the normal start does not block a demo run
            S.stcheck.blocking = lambda: [{"title": "Retargeter settings changed"}]
            assert post("/api/inference/cmd/start", {"override": True}).status_code == 409
            pre = {i["title"]: i for i in st()["demo"]["preflight"]}
            assert pre["Station check"]["status"] == "warn" and "Retargeter" in pre["Station check"]["text"]

            # hand torque in demo mode: the hand opens with the move, but is not held open afterwards (no hold)
            saved = (S.monitor.ready, S.monitor.call, S.monitor.hand_command)
            S.monitor.ready, S.monitor.call, S.monitor.hand_command = (lambda key: True), (lambda *a, **k: (True, "")), (lambda v: True)
            try:
                if S.hand_open_pose() is not None:
                    S.operate.hand_open_until = None
                    S.operate.open_hand(time.time())
                    assert S.operate.hand_open_until is None and S.operate.torque   # on for the move, no hold
                    S.demo.on = False
                    S.operate.open_hand(time.time())
                    assert S.operate.hand_open_until is not None   # outside demo mode the hold stays as it was
                    S.operate.hand_open_until = None
                    S.demo.on = True
            finally:
                S.monitor.ready, S.monitor.call, S.monitor.hand_command = saved
                S.demo.on = True

            # run 1: red cube -> red policy; TA clock; APE stops it 30 s (here 1 s) + margin after the mark
            D.TA_SECONDS = 1.0
            post("/api/demo/settings", {"margin_s": 0.5})
            time.sleep(1.2)   # run ids are per second
            r = post("/api/demo/start")
            assert r.status_code == 200, r.text
            assert "red policy runs" in r.json()["note"]
            d = st()["demo"]
            assert d["current"]["n"] == 1 and d["current"]["colour"] == "red" and d["current"]["run"] == red[0]
            assert post("/api/demo/start").status_code == 409   # one run at a time
            assert post("/api/demo/settings", {"subtask": "2.1"}).status_code == 409
            assert wait(lambda: st()["procs"]["inference"]["policy_on"])
            assert post("/api/demo/ta").status_code == 200
            assert wait(lambda: st()["demo"]["current"] is None, 10)
            run1 = st()["demo"]["runs"]["2.2"][0]
            assert run1["end_reason"].startswith("stopped by APE") and run1["ta_at_s"] is not None and run1["trial"]
            assert wait(lambda: st()["eval"]["state"] == "idle", 30)
            t = c.get("/api/eval").json()["trials"][0]
            assert t["id"] == run1["trial"] and t["end_reason"] == "demo_time"
            assert t["demo_day"] == {"subtask": "2.2", "run_number": 1, "controller": "multipanda", "start_pose": "center"}
            assert t["colour_switch"]["policy"] == "red"

            # run 2: stopped by the operator; then the official count and a note
            time.sleep(1.2)
            assert post("/api/demo/start").status_code == 200
            assert wait(lambda: st()["procs"]["inference"]["policy_on"])
            assert post("/api/demo/stop").status_code == 200
            assert wait(lambda: st()["demo"]["current"] is None, 10)
            assert st()["demo"]["runs"]["2.2"][1]["end_reason"] == "stopped by the operator"
            assert post("/api/demo/run", {"subtask": "2.2", "n": 2, "official": 3, "note": "TA: 3"}).status_code == 200
            d = st()["demo"]
            assert d["runs"]["2.2"][1]["score"] == 3 and d["medians"]["2.2"] == 1.5
            assert wait(lambda: st()["eval"]["state"] == "idle", 30)

            # the ROS 1 impedance controller: no multipanda state; the relay and a fresh arm pose stand in for it
            state["robot"] = False
            post("/api/demo/settings", {"controller": "impedance"})
            time.sleep(0.3)
            r = post("/api/demo/start")
            assert r.status_code == 409 and "relay" in r.json()["detail"]
            assert post("/api/demo/relay_start").status_code == 200
            assert wait(lambda: st()["demo"]["relay"]["running"])
            pre = {i["title"]: i for i in st()["demo"]["preflight"]}
            assert pre["Controller"]["status"] == "ok" and pre["End-effector settings"]["status"] == "info"
            time.sleep(1.2)
            r = post("/api/demo/start")
            assert r.status_code == 200, r.text
            assert wait(lambda: st()["procs"]["inference"]["policy_on"])
            time.sleep(1.0)
            assert st()["procs"]["inference"]["policy_on"]   # the watchdog does not stop it for the missing robot state
            assert post("/api/demo/relay_stop").status_code == 409   # it carries the policy's commands
            state["feed"] = False   # the arm pose stops: the watchdog stops the policy, the run ends
            assert wait(lambda: st()["demo"]["current"] is None, 10)
            assert "arm pose" in st()["demo"]["runs"]["2.2"][2]["end_reason"]
            state["feed"] = True
            threading.Thread(target=feed, daemon=True).start()
            assert post("/api/demo/relay_stop").status_code == 200
            assert wait(lambda: st()["eval"]["state"] == "idle", 30)
            t = c.get("/api/eval").json()["trials"][0]
            assert t["demo_day"]["controller"] == "impedance"

            # remove a run, new series: kept in the archive
            assert post("/api/demo/run", {"subtask": "2.2", "n": 1, "remove": True}).status_code == 200
            assert [e["n"] for e in st()["demo"]["runs"]["2.2"]] == [1, 2]
            assert post("/api/demo/new_series", {"subtask": "2.2"}).status_code == 200
            d = st()["demo"]
            assert d["runs"]["2.2"] == [] and d["archived"] == 3
            # demo mode off: the impedance path is off too, multipanda is required again
            post("/api/demo/settings", {"on": False})
            assert S._robot_ready()[0] is False and S._background_paused() == ""
        finally:
            state["feed"] = False
            S.relay.stop() if S.relay.running else None
            post("/api/inference/stop")
            wait(lambda: not st()["procs"]["inference"]["running"], 25)


def test_failed_grasp_check(S):
    """The failed-grasp check: APE reads the policy's hand output and the thumb current, and after N failed grasps in a
    row stops the policy, moves to the center pose and starts the policy again, while the run goes on as one run."""
    from fastapi.testclient import TestClient

    all3 = ("20261204-110000_all3_act", "checkpoints/best_model.pth")
    state = {"feed": True, "current": 120.0}
    moves = []

    def feed():
        while state["feed"]:
            m = S.monitor
            if m is not None:
                m.robot, m.robot_stamp, m.checks = {"mode": "ready", "mode_id": 2, "success_rate": 1.0, "current_errors": [], "last_motion_errors": []}, time.time(), {"controller_listening": 1}
                m.arm_pos, m.arm_stamp = (0.45, 0.0, 0.40), time.time()
                if state["current"] is not None:   # the hand node's motor currents (mA), thumb = joint 1
                    m.tele["hand_current"] = [50.0, state["current"]] + [50.0] * 15
                    m.stamps["hand_current"] = [time.time()]
            time.sleep(0.05)

    def grasp(current=120.0, steps=12):
        """One hand closing of the policy, step by step as the ROS callback delivers it."""
        state["current"] = current
        time.sleep(0.15)
        for flex in [0.10] + [0.60] * steps + [0.10]:
            S.grasp_guard.feed([flex] * 17)

    def move2center():
        moves.append(time.time())
        assert not S.inference.policy_on   # the policy is stopped before the arm is moved
        S.monitor.move_until = time.time() + state.get("move_s", 0.6)
        return "The arm is moving to the center pose."

    saved = (S.operate.move2center, S.operate.move_stop)
    S.operate.move2center = move2center
    S.operate.move_stop = lambda: moves.append("stopped") or setattr(S.monitor, "move_until", 0.0)
    with TestClient(S.app) as c:
        S.monitor.policy_command = lambda text: S.inference.write(text.encode() + b"\n")
        S.inference.node_ready = lambda: True
        S.stcheck.blocking = lambda: []
        threading.Thread(target=feed, daemon=True).start()
        post = lambda path, body=None: c.post(path, json=body or {})
        status = lambda: c.get("/api/status").json()
        inf = lambda: status()["procs"]["inference"]
        pre = lambda: {i["title"]: i for i in status()["demo"]["preflight"]}

        def wait(cond, seconds=15):
            end = time.time() + seconds
            while time.time() < end:
                if cond():
                    return True
                time.sleep(0.05)
            return False

        def stop_launch():
            post("/api/inference/stop")
            assert wait(lambda: not inf()["running"], 25)

        def start_run():
            time.sleep(1.2)   # run ids are per second
            r = post("/api/demo/start")
            assert r.status_code == 200, r.text
            assert wait(lambda: inf()["policy_on"])

        def end_run():
            assert post("/api/demo/stop").status_code == 200
            assert wait(lambda: status()["demo"]["current"] is None, 10)
            assert wait(lambda: status()["eval"]["state"] == "idle", 30)
            return c.get("/api/eval").json()["trials"][0]

        try:
            body = {"run": all3[0], "ckpt": all3[1], "preview": False, "override": True}
            for bad in (1, 7, "three"):
                assert post("/api/inference/start", {**body, "grasp_reset": bad}).status_code == 400
            assert post("/api/inference/start", {**body, "grasp_reset": 3, "recovery": {"session": "s99_2026-12-07_test"}}).status_code == 400
            post("/api/demo/settings", {"on": True, "subtask": "2.1", "controller": "multipanda", "grasp_reset": 0, "preset": {"subtask": "2.1", "run": all3[0], "ckpt": all3[1]}})

            # off by default: failed grasps change nothing
            assert post("/api/inference/start", body).status_code == 200
            assert inf()["grasp_reset"] == 0 and inf()["grasp"] is None and "Failed-grasp check" not in pre()
            start_run()
            for _ in range(5):
                grasp()
            time.sleep(0.5)
            assert moves == [] and inf()["policy_on"]
            assert "grasp_returns" not in end_run()
            stop_launch()
            # a preview never gets it
            assert post("/api/inference/start", {**body, "preview": True, "grasp_reset": 3}).status_code == 200
            assert inf()["grasp_reset"] == 0
            stop_launch()

            # on: the Checks table follows the launch, the card's setting and the motor currents
            post("/api/demo/settings", {"grasp_reset": 3})
            assert post("/api/inference/start", {**body, "grasp_reset": 4}).status_code == 200
            assert pre()["Failed-grasp check"]["status"] == "warn"   # the launch has 4, the card says 3
            stop_launch()
            assert post("/api/inference/start", {**body, "grasp_reset": 3}).status_code == 200
            assert pre()["Failed-grasp check"]["status"] == "ok" and inf()["grasp"]["fails"] == 3
            # the launch never hears of it: APE only reads
            assert not any(a.split(":=")[0].startswith("grasp") for a in S.inference.argv)   # (the checkout path may hold the word)

            # run 1: two failed grasps and a held cube are no reason; three failed in a row are
            start_run()
            grasp(); grasp(); grasp(900.0)
            assert inf()["grasp"]["streak"] == 0 and inf()["grasp"]["last"]["outcome"] == "held"
            grasp(); grasp()
            assert inf()["grasp"]["streak"] == 2 and moves == []
            grasp()
            assert wait(lambda: inf()["grasp"]["state"] == "moving", 5)
            assert not inf()["policy_on"]
            s = status()
            assert s["demo"]["current"] and s["eval"]["state"] == "running"   # the run goes on while the arm moves back
            r = post("/api/inference/cmd/start", {"override": True})
            assert r.status_code == 409 and "failed-grasp check" in r.json()["detail"]   # nobody starts it in between
            assert wait(lambda: inf()["policy_on"] and not inf()["grasp"]["state"], 8)
            g = inf()["grasp"]
            assert len(moves) == 1 and len(g["returns"]) == 1 and g["returns"][0]["result"] == "policy started again at the center pose"
            assert g["streak"] == 0 and status()["demo"]["current"]["n"] == 2 and status()["eval"]["state"] == "running"   # still the same run (the second of this test)
            grasp(); grasp()
            assert len(moves) == 1   # the row starts again after a move back
            grasp()
            assert wait(lambda: len(inf()["grasp"]["returns"]) == 2 and inf()["policy_on"] and not inf()["grasp"]["state"], 10)
            t = end_run()
            assert t["grasp_fail_reset"] == 3 and len(t["grasp_returns"]) == 2 and t["grasp_counts"]["failed"] == 8
            assert all(r["took_s"] is not None and r["inference_log"] for r in t["grasp_returns"])
            assert t["end_reason"] == "operator" and len(status()["demo"]["runs"]["2.1"]) == 2   # one run, not three

            # run 2: Stop run during the move back: the move stops and the policy is not started again
            state["move_s"] = 5.0
            start_run()
            assert inf()["grasp"]["returns"] == []   # a new run counts from zero
            grasp(); grasp(); grasp()
            assert wait(lambda: inf()["grasp"]["state"] == "moving", 5)
            assert post("/api/demo/stop").status_code == 200
            assert wait(lambda: not inf()["grasp"]["state"], 5) and "stopped" in moves
            time.sleep(1.0)
            assert not inf()["policy_on"] and inf()["grasp"]["returns"][0]["result"] == "stopped by the operator"
            assert wait(lambda: status()["demo"]["current"] is None, 10)
            assert wait(lambda: status()["eval"]["state"] == "idle", 30)
            state["move_s"] = 0.6

            # run 3: the move is refused (here: by the stand-in): the policy starts again where the arm is
            def refused():
                raise S.ControlError("The robot is not ready (reflex).")
            S.operate.move2center = refused
            start_run()
            grasp(); grasp(); grasp()
            assert wait(lambda: len(inf()["grasp"]["returns"]) == 1 and inf()["policy_on"] and not inf()["grasp"]["state"], 10)
            assert "no move (The robot is not ready (reflex).)" in inf()["grasp"]["returns"][0]["result"]
            S.operate.move2center = move2center

            # without motor currents no grasp is judged and nothing happens
            n = len(moves)
            state["current"] = None
            time.sleep(0.8)
            assert pre()["Failed-grasp check"]["status"] == "bad"
            for _ in range(5):
                grasp(None)
            time.sleep(0.5)
            assert len(moves) == n and inf()["policy_on"] and inf()["grasp"]["counts"]["unknown"] == 5
            end_run()

            # the TA's time runs out during the move back: the run ends there, no new start
            state.update(current=120.0, move_s=1.5)
            D.TA_SECONDS = 1.0
            post("/api/demo/settings", {"margin_s": 0.5})
            start_run()
            assert post("/api/demo/ta").status_code == 200
            grasp(); grasp(); grasp()
            assert wait(lambda: status()["demo"]["current"] is None, 10)
            last = status()["demo"]["runs"]["2.1"][-1]
            assert last["end_reason"].startswith("stopped by APE") and not inf()["policy_on"]
            assert inf()["grasp"]["returns"][0]["result"] == "the run's time was over"
            assert wait(lambda: status()["eval"]["state"] == "idle", 30)
            assert c.get("/api/eval").json()["trials"][0]["end_reason"] == "demo_time"
        finally:
            state["feed"] = False
            S.operate.move2center, S.operate.move_stop = saved
            D.TA_SECONDS = 30.0
            post("/api/demo/settings", {"on": False, "grasp_reset": 0, "margin_s": 3})
            post("/api/inference/stop")
            wait(lambda: not inf()["running"], 25)
