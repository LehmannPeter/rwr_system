"""Colour switch (colour_switch.py) without ROS or a camera: the detector and the decision on drawn arena images, then the
server's launch and Start policy with tests/mock_inference_stdin.py as the policy launch.

Run from ape_ui/ with numpy, opencv, fastapi, httpx and pytest importable:
    python -m pytest -q tests/test_colour_switch.py      (on its own: it imports the server with its own workspace)
"""
import csv
import json
import os
import sys
import tempfile
import threading
import time
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import colour_switch as C  # noqa: E402

BGR = {"red": (20, 20, 220), "blue": (200, 90, 20), "yellow": (0, 215, 255), "white": (235, 235, 235), "wood": (70, 140, 200)}
L = C.REFERENCE_LINES


def corners():
    """The floor's corners (px at 480x270): where neighbouring edges meet."""
    out = []
    for i, j in ((0, 1), (1, 3), (3, 2), (2, 0)):   # red-blue, blue-white, white-yellow, yellow-red
        out.append(np.linalg.solve(np.array([L[i, :2], L[j, :2]]), np.array([L[i, 2], L[j, 2]])))
    return np.array(out)


CENTRE = corners().mean(axis=0)


def arena(cube=None, colour="red", at=None, size=960):
    """The workspace camera's picture (BGR, size x size*9/16): wooden floor, the four slopes in their colours, and a
    cube of about 3 cm (24 px at 480x270) at `at` (px at 480x270, default the floor's centre)."""
    yy, xx = np.mgrid[0:270, 0:480]
    d = [L[i, 0] * xx + L[i, 1] * yy - L[i, 2] for i in range(4)]
    img = np.full((270, 480, 3), 60, np.uint8)
    inside = (d[0] > 0) & (d[1] > 0) & (d[2] > 0) & (d[3] > 0)
    img[inside] = BGR["wood"]
    for i, side in enumerate(C.SIDES):   # a band outside each edge
        others = [j for j in range(4) if j != i and abs(float(L[i, :2] @ L[j, :2])) < 0.5]
        band = (d[i] <= 0) & (d[i] > -60) & (d[others[0]] > -60) & (d[others[1]] > -60) & ~inside
        img[band] = BGR[side]
    if cube:
        x, y = CENTRE if at is None else at
        cv2.rectangle(img, (int(x - 12), int(y - 12)), (int(x + 12), int(y + 12)), BGR[cube], -1)
    return cv2.resize(img, (size, size * 9 // 16), interpolation=cv2.INTER_NEAREST)


class Camera:
    """latest() for collect(): a new frame every `period` s of a fake clock, showing what `picture` says."""

    def __init__(self, picture, period=0.1, start=1000.0):
        self.picture, self.period, self.t = picture, period, start

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += s

    def latest(self):
        k = int(self.t / self.period)
        return (k * self.period, self.picture(k)) if self.picture is not None else None


# -- the detector ---------------------------------------------------------------------------------------------
def test_reference_edges_are_the_placement_guides():
    import placement
    assert np.allclose(np.array(placement.REFERENCE_LINES, float), L) and tuple(placement.SIDES) == C.SIDES


@pytest.mark.parametrize("colour", ["red", "blue", "yellow"])
def test_each_cube_colour_is_found(colour):
    f = C.frame_cubes(arena(colour))
    assert f[colour] is not None and all(b is None for c, b in f.items() if c != colour)
    assert C.decide([f] * C.FIRST_FRAMES)[0] == colour


def test_slopes_alone_are_no_cube():
    assert all(b is None for b in C.frame_cubes(arena()).values())
    assert C.decide([C.frame_cubes(arena())] * 10)[0] is None


def test_cube_off_the_floor_is_ignored():
    assert C.frame_cubes(arena("red", at=(30, 30)))["red"] is None


def test_red_cube_at_the_foot_of_its_slope_keeps_its_floor_side():
    # 20 px inside the red edge: the part on the floor is found, the slope is not taken for a cube
    n = L[0, :2] / np.linalg.norm(L[0, :2])
    foot = CENTRE + n * (L[0, 2] - L[0, :2] @ CENTRE) / np.linalg.norm(L[0, :2]) + 20 * n
    assert C.frame_cubes(arena("red", at=foot))["red"] is not None


def test_only_red_starts_the_red_policy():
    assert C.choose("red") == C.RED
    assert C.choose("blue") == C.choose("yellow") == C.choose(None) == C.OTHER


def test_each_colour_starts_its_own_specialist_when_there_is_one():
    assert C.choose("blue", ("red", "blue")) == "blue" and C.choose("red", ("red", "blue")) == "red"
    assert C.choose("yellow", ("red", "blue")) == C.OTHER            # no yellow specialist: the all-colour policy
    assert C.choose("red", ("blue",)) == C.OTHER                     # red has none here
    assert C.choose(None, ("red", "blue", "yellow")) == C.OTHER      # unclear: always the all-colour policy
    assert C.choose("red", ()) == C.OTHER
    cam = Camera(lambda k: arena("blue"))
    d = C.collect(cam.latest, sleep=cam.sleep, clock=cam.clock, specialists=("red", "blue"))
    assert (d["colour"], d["policy"]) == ("blue", "blue")
    cam = Camera(lambda k: arena("yellow"))
    d = C.collect(cam.latest, sleep=cam.sleep, clock=cam.clock, specialists=("red", "blue"))
    assert (d["colour"], d["policy"]) == ("yellow", C.OTHER)
    w = C.Watch()
    for k in range(5):
        w.observe(arena("yellow"), t=float(k) * 0.3)
    assert w.info(now=1.5)["policy"] == C.OTHER and w.info(now=1.5, specialists=("yellow",))["policy"] == "yellow"


def test_split_votes_are_unclear():
    red, blue = C.frame_cubes(arena("red")), C.frame_cubes(arena("blue"))
    assert C.decide([red] * 3 + [blue] * 2)[0] is None   # red in 3 of 5 frames with a cube: below 70 %
    assert C.decide([red] * 4 + [blue] * 1)[0] == "red"   # 4 of 5: enough
    assert C.decide([red, blue] * 3)[0] is None           # a tie is never decided
    assert C.decide([red] * 4 + [C.frame_cubes(arena())])[0] == "red"


# -- the decision at Start policy -------------------------------------------------------------------------------
def test_decides_after_five_new_frames():
    cam = Camera(lambda k: arena("red"))
    d = C.collect(cam.latest, sleep=cam.sleep, clock=cam.clock)
    assert (d["colour"], d["policy"], d["frames"], d["problem"]) == ("red", C.RED, C.FIRST_FRAMES, "")
    assert 0.4 <= d["seconds"] <= 0.6


def test_unclear_looks_on_up_to_ten_frames_then_runs_the_all_colour_policy():
    cam = Camera(lambda k: arena())
    d = C.collect(cam.latest, sleep=cam.sleep, clock=cam.clock)
    assert (d["colour"], d["policy"], d["frames"]) == (None, C.OTHER, C.MAX_FRAMES) and d["problem"]


def test_a_late_clear_picture_is_used():
    # the first two new frames blue, then red: split after five (red 3 of 5), red after seven (5 of 7)
    cam = Camera(lambda k: arena("blue") if k % 10 in (1, 2) else arena("red"))
    d = C.collect(cam.latest, sleep=cam.sleep, clock=cam.clock)
    assert d["colour"] == "red" and d["frames"] == 7 and d["votes"]["blue"] == 2


def test_no_camera_means_the_all_colour_policy():
    cam = Camera(None)
    d = C.collect(cam.latest, sleep=cam.sleep, clock=cam.clock)
    assert (d["colour"], d["policy"], d["frames"]) == (None, C.OTHER, 0) and "no workspace camera image" in d["problem"]
    assert C.MAX_WAIT_S <= d["seconds"] < C.MAX_WAIT_S + 0.1


def test_old_and_repeated_frames_are_not_counted():
    cam = Camera(lambda k: arena("red"), period=1.0)   # a camera at 1 frame per second: the same frame is seen many times
    d = C.collect(cam.latest, sleep=cam.sleep, clock=cam.clock)
    assert d["frames"] <= 2 and d["colour"] is None and "only" in d["problem"]   # too few new frames in 2 s: not trusted
    old = Camera(lambda k: arena("red"))
    d = C.collect(lambda: (500.0, arena("red")), since=900.0, sleep=old.sleep, clock=old.clock)   # older than the press
    assert d["frames"] == 0 and d["policy"] == C.OTHER


def test_watch_shows_what_would_start():
    w = C.Watch()
    assert w.info(now=0) is None
    for k in range(4):
        w.observe(arena("red"), t=float(k))
    assert w.info(now=3.0)["policy"] == C.RED
    assert w.info(now=10.0) is None   # nothing recent
    for k in range(12):
        w.observe(arena("yellow"), t=20.0 + k * 0.5)
    i = w.info(now=25.5)
    assert i["colour"] == "yellow" and i["policy"] == C.OTHER and i["frames"] <= C.MAX_FRAMES


# -- the server: launch with two policies, Start policy decides, the run is kept under the policy that ran -------
@pytest.fixture(scope="module")
def S():
    pytest.importorskip("fastapi")
    ws = Path(tempfile.mkdtemp(prefix="ape_switch_ws_"))
    for run in ("20261204-100000_red_act", "20261204-110000_all3_act", "20261204-120000_cmd_act",
                "20261207-030000_blue_act", "20261207-030100_yellow_act"):
        (ws / "policies" / run / "checkpoints").mkdir(parents=True)
        (ws / "policies" / run / "checkpoints" / "best_model.pth").write_bytes(b"not a real checkpoint")
        cfg = "dataset_name: x\nalgo_cfg:\n  _target_: srl_il.algo.act.ACTPolicyTrainer\n" + ("task_command:\n  enabled: true\n" if "cmd" in run else "")
        (ws / "policies" / run / "config.yaml").write_text(cfg)
    os.environ.update(RWR_WS=str(ws), APE_SETTINGS_FILE=str(ws / "ape_settings.json"),
                      APE_INFERENCE_TEST_CMD=json.dumps([sys.executable, str(HERE / "mock_inference_stdin.py")]))
    os.environ.pop("APE_POLICY_DIR", None)
    sys.argv = ["server.py"]
    import server
    server.external_launches = lambda own: []
    return server


def test_server_flow(S):
    from fastapi.testclient import TestClient

    picture = {"img": arena("red")}
    feeding = {"on": True}

    def feed():   # what the ROS camera callback does: 10 workspace images per second; the robot is Ready
        while feeding["on"]:
            m = S.monitor
            if m is not None:
                m.robot, m.robot_stamp, m.checks = {"mode": "ready", "mode_id": 2, "success_rate": 1.0, "current_errors": [], "last_motion_errors": []}, time.time(), {"controller_listening": 1}
                if picture["img"] is not None:
                    img = picture["img"]
                    m.frames["oakd_front_view"] = (time.time(), types.SimpleNamespace(height=img.shape[0], width=img.shape[1], step=img.shape[1] * 3, encoding="bgr8", data=img.tobytes()))
            time.sleep(0.1)

    red, all3 = ("20261204-100000_red_act", "checkpoints/best_model.pth"), ("20261204-110000_all3_act", "checkpoints/best_model.pth")
    with TestClient(S.app) as c:
        S.monitor.policy_command = lambda text: S.inference.write(text.encode() + b"\n")   # the mock takes commands on its terminal
        S.inference.node_ready = lambda: True
        threading.Thread(target=feed, daemon=True).start()
        post = lambda path, body=None: c.post(path, json=body or {})
        inf = lambda: c.get("/api/status").json()["procs"]["inference"]

        def wait(cond, seconds=15):
            end = time.time() + seconds
            while time.time() < end:
                if cond():
                    return True
                time.sleep(0.1)
            return False

        try:
            body = {"run": all3[0], "ckpt": all3[1], "preview": False, "override": True}
            # refused launches
            r = post("/api/inference/start", {**body, "red_run": all3[0], "red_ckpt": all3[1]})
            assert r.status_code == 400 and "same" in r.json()["detail"]
            r = post("/api/inference/start", {**body, "red_run": red[0], "red_ckpt": "checkpoints/nope.pth"})
            assert r.status_code == 400 and "Red policy" in r.json()["detail"]
            r = post("/api/inference/start", {**body, "red_run": "20261204-120000_cmd_act", "red_ckpt": all3[1]})
            assert r.status_code == 400 and "target-colour" in r.json()["detail"]

            # the launch loads both
            r = post("/api/inference/start", {**body, "red_run": red[0], "red_ckpt": red[1]})
            assert r.status_code == 200, r.text
            i = r.json()
            assert (i["red_run"], i["red_ckpt"], i["run"]) == (red[0], red[1], all3[0])
            assert f"red_policy_ckpt_path:={S.POLICIES / red[0] / red[1]}" in i["command"]
            assert wait(lambda: (inf()["switch_now"] or {}).get("colour") == "red"), inf()["switch_now"]   # the card shows what would start
            assert inf()["switch_now"]["policy"] == "red"

            def one_run(img, want_colour, want_policy):
                picture["img"] = img
                time.sleep(1.2)   # run ids are per second
                r = post("/api/inference/cmd/start", {"override": True})
                assert r.status_code == 200, r.text
                assert "Colour switch" in r.json()["note"]
                assert wait(lambda: c.get("/api/status").json()["eval"]["state"] == "running")
                i = inf()
                assert i["policy_on"] and i["active"] == ("red" if want_policy == "red" else "main") and i["switch"]["colour"] == want_colour
                time.sleep(0.5)
                post("/api/inference/cmd/stop")
                assert wait(lambda: c.get("/api/status").json()["eval"]["state"] == "idle", 30)
                t = c.get("/api/eval").json()["trials"][0]
                cs = t["colour_switch"]
                assert (cs["colour"], cs["policy"]) == (want_colour, want_policy)
                assert cs["red"] == {"run": red[0], "ckpt": red[1]} and cs["other"] == {"run": all3[0], "ckpt": all3[1]}
                ran = red if want_policy == "red" else all3
                assert (t["run"], t["ckpt"]) == ran and t["folder"].startswith(ran[0] + "/best_model/")
                return t, r.json()["note"]

            t, note = one_run(arena("red"), "red", "red")
            assert t["colour_switch"]["frames"] == C.FIRST_FRAMES and "red policy runs" in note
            log = b"".join(d for _, d in S.inference.read_since(0)).decode(errors="replace")
            assert "Running the red policy" in log
            one_run(arena("blue"), "blue", "other")
            one_run(arena("yellow"), "yellow", "other")
            t, note = one_run(arena(), None, "other")
            assert t["colour_switch"]["frames"] == C.MAX_FRAMES and "unclear" in note
            t, _ = one_run(None, None, "other")   # no camera image at all
            assert "no workspace camera image" in t["colour_switch"]["problem"]

            rows = list(csv.DictReader(open(S.evals.folder / "trials.csv")))
            assert [(r["switch_colour"], r["switch_policy"], r["run"]) for r in rows] == [
                ("red", "red", red[0]), ("blue", "other", all3[0]), ("yellow", "other", all3[0]),
                ("unclear", "other", all3[0]), ("unclear", "other", all3[0])]

            # a start from a terminal (not through the page): the node's log says which one runs, the camera was not asked
            picture["img"] = arena("red")
            time.sleep(1.2)
            S.inference.write(b"start red\n")
            assert wait(lambda: c.get("/api/status").json()["eval"]["state"] == "running")
            assert inf()["active"] == "red" and inf()["switch"] is None   # the card must not show the last page start's decision
            S.inference.write(b"stop\n")
            assert wait(lambda: c.get("/api/status").json()["eval"]["state"] == "idle", 30)
            t = c.get("/api/eval").json()["trials"][0]
            assert t["run"] == red[0] and t["started_outside_page"] and t["colour_switch"]["policy"] == "red" and t["colour_switch"]["colour"] is None

            # without the switch nothing changes: plain start, no colour_switch in the record
            post("/api/inference/stop")
            assert wait(lambda: not inf()["running"], 25)
            r = post("/api/inference/start", body)
            assert r.status_code == 200 and r.json()["red_run"] is None and "red_policy_ckpt_path" not in r.json()["command"]
            time.sleep(1.2)
            r = post("/api/inference/cmd/start", {"override": True})
            assert r.status_code == 200 and "Colour switch" not in r.json()["note"]
            assert wait(lambda: c.get("/api/status").json()["eval"]["state"] == "running")
            assert inf()["switch_now"] is None and inf()["active"] == "main"
            post("/api/inference/cmd/stop")
            assert wait(lambda: c.get("/api/status").json()["eval"]["state"] == "idle", 30)
            t = c.get("/api/eval").json()["trials"][0]
            assert "colour_switch" not in t and t["run"] == all3[0]
        finally:
            feeding["on"] = False
            post("/api/inference/stop")
            wait(lambda: not inf()["running"], 25)


def test_server_flow_blue_and_yellow_specialists(S):
    """Since 2026-12-07: a specialist per colour. Red + blue loaded: red -> red, blue -> blue, yellow and unclear -> the
    all-colour policy. Then all three: yellow -> yellow, unclear still the all-colour policy."""
    from fastapi.testclient import TestClient

    picture = {"img": arena("blue")}
    feeding = {"on": True}

    def feed():
        while feeding["on"]:
            m = S.monitor
            if m is not None:
                m.robot, m.robot_stamp, m.checks = {"mode": "ready", "mode_id": 2, "success_rate": 1.0, "current_errors": [], "last_motion_errors": []}, time.time(), {"controller_listening": 1}
                if picture["img"] is not None:
                    img = picture["img"]
                    m.frames["oakd_front_view"] = (time.time(), types.SimpleNamespace(height=img.shape[0], width=img.shape[1], step=img.shape[1] * 3, encoding="bgr8", data=img.tobytes()))
            time.sleep(0.1)

    ck = "checkpoints/best_model.pth"
    pol = {"red": "20261204-100000_red_act", "blue": "20261207-030000_blue_act", "yellow": "20261207-030100_yellow_act", "other": "20261204-110000_all3_act"}
    with TestClient(S.app) as c:
        S.monitor.policy_command = lambda text: S.inference.write(text.encode() + b"\n")
        S.inference.node_ready = lambda: True
        threading.Thread(target=feed, daemon=True).start()
        post = lambda path, body=None: c.post(path, json=body or {})
        inf = lambda: c.get("/api/status").json()["procs"]["inference"]

        def wait(cond, seconds=15):
            end = time.time() + seconds
            while time.time() < end:
                if cond():
                    return True
                time.sleep(0.1)
            return False

        def one_run(img, want_colour, want_policy):
            picture["img"] = img
            time.sleep(1.2)   # run ids are per second
            r = post("/api/inference/cmd/start", {"override": True})
            assert r.status_code == 200, r.text
            note = r.json()["note"]
            assert f"so the {'all-colour' if want_policy == 'other' else want_policy} policy runs ({pol[want_policy]})" in note, note
            assert wait(lambda: c.get("/api/status").json()["eval"]["state"] == "running")
            i = inf()
            assert i["policy_on"] and i["active"] == ("main" if want_policy == "other" else want_policy) and i["switch"]["colour"] == want_colour
            time.sleep(0.5)
            post("/api/inference/cmd/stop")
            assert wait(lambda: c.get("/api/status").json()["eval"]["state"] == "idle", 30)
            t = c.get("/api/eval").json()["trials"][0]
            assert (t["colour_switch"]["colour"], t["colour_switch"]["policy"]) == (want_colour, want_policy)
            assert t["run"] == pol[want_policy] and t["folder"].startswith(pol[want_policy] + "/best_model/")
            return t

        def launch(colours):
            body = {"run": pol["other"], "ckpt": ck, "preview": False, "override": True}
            for col in colours:
                body.update({f"{col}_run": pol[col], f"{col}_ckpt": ck})
            r = post("/api/inference/start", body)
            assert r.status_code == 200, r.text
            i = r.json()
            assert i["specialists"] == {col: {"run": pol[col], "ckpt": ck} for col in colours}
            for col in ("red", "blue", "yellow"):
                assert (f"{col}_policy_ckpt_path:={S.POLICIES / pol[col] / ck}" in i["command"]) == (col in colours)
                assert i[f"{col}_run"] == (pol[col] if col in colours else None)
            return i

        try:
            body = {"run": pol["other"], "ckpt": ck, "preview": False, "override": True}
            r = post("/api/inference/start", {**body, "blue_run": pol["other"], "blue_ckpt": ck})
            assert r.status_code == 400 and "blue policy is the same" in r.json()["detail"]
            r = post("/api/inference/start", {**body, "yellow_run": pol["yellow"], "yellow_ckpt": "checkpoints/nope.pth"})
            assert r.status_code == 400 and "Yellow policy" in r.json()["detail"]

            launch(("red", "blue"))
            assert wait(lambda: (inf()["switch_now"] or {}).get("policy") == "blue"), inf()["switch_now"]
            t = one_run(arena("blue"), "blue", "blue")
            assert t["colour_switch"]["blue"] == {"run": pol["blue"], "ckpt": ck} and "yellow" not in t["colour_switch"]
            one_run(arena("red"), "red", "red")
            one_run(arena("yellow"), "yellow", "other")    # no yellow specialist loaded
            one_run(arena(), None, "other")                # unclear
            post("/api/inference/stop")
            assert wait(lambda: not inf()["running"], 25)

            launch(("blue",))                              # a blue specialist alone: red goes to the all-colour policy
            one_run(arena("red"), "red", "other")
            one_run(arena("blue"), "blue", "blue")
            post("/api/inference/stop")
            assert wait(lambda: not inf()["running"], 25)

            launch(("red", "blue", "yellow"))
            one_run(arena("yellow"), "yellow", "yellow")
            one_run(arena("blue"), "blue", "blue")
            one_run(None, None, "other")                   # no camera image: the all-colour policy
            rows = list(csv.DictReader(open(S.evals.folder / "trials.csv")))
            assert [(r["switch_colour"], r["switch_policy"]) for r in rows[-3:]] == [("yellow", "yellow"), ("blue", "blue"), ("unclear", "other")]
        finally:
            feeding["on"] = False
            post("/api/inference/stop")
            wait(lambda: not inf()["running"], 25)
