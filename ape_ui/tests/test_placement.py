"""Placement guide without ROS or a camera: placement.py on drawn arena images, then the server with a stand-in for
its ROS node.

Run from ape_ui/ with numpy, opencv, fastapi, httpx and pytest importable:
    python -m pytest -q tests/test_placement.py
"""
import csv
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import placement as P  # noqa: E402

cv2 = pytest.importorskip("cv2")
BGR = {"red": (40, 40, 215), "blue": (200, 110, 25), "yellow": (15, 200, 250), "white": (238, 238, 236), "wood": (90, 150, 200),
       "cube_red": (30, 30, 190), "cube_blue": (140, 125, 20), "cube_yellow": (10, 170, 235)}


def arena_image(cube=None, colour="red", shift=(0, 0), hide=None):
    """A 480x270 picture of the arena as the workspace camera sees it. cube: (x, y) in arena cm. shift: the whole arena
    moved by this many pixels. hide: an edge covered by a dark arm."""
    L = np.array(P.REFERENCE_LINES, float)
    L[:, 2] += L[:, :2] @ np.array(shift, float)
    yy, xx = np.mgrid[0:270, 0:480]
    d = [L[i, 0] * xx + L[i, 1] * yy - L[i, 2] for i in range(4)]
    img = np.zeros((270, 480, 3), np.uint8)
    img[:] = (60, 60, 60)
    inside = (d[0] > 0) & (d[1] > 0) & (d[2] > 0) & (d[3] > 0)
    img[inside] = BGR["wood"]
    for i, s in enumerate(P.SIDES):          # each surface: a band outside its edge, between its two neighbours' lines
        others = [j for j in range(4) if j != i and abs(float(L[i, :2] @ L[j, :2])) < 0.5]
        band = (d[i] <= 0) & (d[i] > -70) & (d[others[0]] > -70) & (d[others[1]] > -70) & ~inside
        img[band & (img[..., 0] == 60)] = BGR[s]
    if hide:
        i = P.SIDES.index(hide)
        img[(np.abs(d[i]) < 14)] = (15, 15, 15)
    if cube is not None:
        a = P.Arena(P.FLOOR_CM)
        a.lines = L
        a.fits = {s: [(0.0, *L[i]), (0.1, *L[i])] for i, s in enumerate(P.SIDES)}
        a._solve(0.2)
        px = a.to_px(*cube)
        cv2.rectangle(img, (int(px[0] - 15), int(px[1] - 15)), (int(px[0] + 15), int(px[1] + 15)), BGR["cube_" + colour], -1)
    return img


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(tmp_path, history=None, **saved):
    f = tmp_path / "settings.json"
    if saved:
        f.write_text(json.dumps(saved))
    h = tmp_path / "history.json"
    h.write_text(json.dumps(history or {"grasps": [], "policy_failures": []}))
    return P.Guide(f, tmp_path / "data", history_file=h, clock=Clock()), f


def watch(g, img, seconds=1.2):
    for _ in range(int(seconds / 0.3) + 1):
        g.clock.t += 0.3
        g.observe(img)


# -- targets ---------------------------------------------------------------------------------------
def test_edge_targets_are_about_one_cell_apart():
    w, h = P.FLOOR_CM
    for s in P.SIDES:
        pts = P.edge_points(s, P.FLOOR_CM, "foot")
        assert len(pts) == (8 if s in ("red", "white") else 6)
        steps = [np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(pts, pts[1:])]
        assert 3.4 < min(steps) and max(steps) < 4.6
        assert all(0 < x < w and 0 < y < h for x, y in pts)
        shifted = P.edge_points(s, P.FLOOR_CM, "foot", shift=True)
        assert len(shifted) == len(pts) - 1      # the repeat round lies between the first round's targets
    assert all(y < 0 for _, y in P.edge_points("blue", P.FLOOR_CM, "surface"))
    assert all(x > w for x, _ in P.edge_points("red", P.FLOOR_CM, "surface"))
    assert len(P.wood_cells(P.FLOOR_CM)) > 10


def test_off_by_default_and_settings_survive(tmp_path):
    g, f = make(tmp_path, after_stop="center")
    assert g.mode == "off" and g.target() is None
    g.recording_started(); g.recording_stopped()
    assert g.demo_saved("s21", "a.h5") is None and not g.log_file.exists()
    g.set(mode="single", colour="blue", where="surface", surface="yellow")
    saved = json.loads(f.read_text())
    assert saved["after_stop"] == "center" and saved["placement"]["colour"] == "blue"
    g2 = P.Guide(f, tmp_path / "data", history_file=tmp_path / "history.json")
    assert (g2.mode, g2.colour, g2.where, g2.surface) == ("single", "blue", "surface", "yellow")
    with pytest.raises(P.PlacementError):
        g.set(where="ceiling")
    with pytest.raises(P.PlacementError):
        g.set(recording=True, colour="red")


def test_plan_moves_on_with_saved_demos_only(tmp_path):
    g, _ = make(tmp_path)
    g.set(mode="single", colour="red", where="foot", surface="yellow")
    first = g.target()
    assert first["index"] == 0 and first["of"] == 6 and first["round"] == 1 and first["orientation"] == "c0"
    g.recording_started(); g.recording_stopped(); g.demo_discarded()
    assert g.target()["index"] == 0                       # discarded: same target again
    seen = []
    for i in range(6 + 5):
        seen.append((g.target()["round"], g.target()["index"], g.target()["orientation"]))
        g.recording_started(); g.recording_stopped()
        assert g.demo_saved("s21_x", f"d{i}.h5")["placements"][0]["source"] == "not seen"
    assert seen[:6] == [(1, i, ("c0", "c1", "c2")[i % 3]) for i in range(6)]
    assert seen[6][:2] == (2, 0) and len({s[1] for s in seen[6:]}) == 5      # round 2: the five targets in between
    assert g.target()["round"] == 3
    rows = list(csv.DictReader(open(g.log_file)))
    assert len(rows) == 11 and rows[0]["where"] == "foot" and rows[0]["surface"] == "yellow" and rows[0]["x"] == ""
    g.skip(-1)
    assert g.target()["round"] == 2
    g.restart()
    assert g.target()["index"] == 0 and g.target()["round"] == 1
    g.set(surface="blue")                                 # another plan has its own progress
    assert g.target()["index"] == 0


def test_wood_goes_to_the_least_covered_cell(tmp_path):
    cells = P.wood_cells(P.FLOOR_CM)
    hist = {"grasps": [{"c": "red", "x": x, "y": y, "s": "s04"} for x, y in cells[1:] for _ in range(3)], "policy_failures": []}
    g, _ = make(tmp_path, history=hist)
    g.set(mode="single", colour="red", where="wood")
    t = g.target()
    assert (t["x"], t["y"]) == cells[0] and t["count"] == 0
    g.set(colour="blue")                                  # no blue grasps anywhere: any cell, count 0
    assert g.target()["count"] == 0
    g.skip()
    assert (g.target()["x"], g.target()["y"]) != (t["x"], t["y"]) or g.colour == "blue"


# -- camera ----------------------------------------------------------------------------------------
def test_finds_arena_and_cube_and_says_on_target(tmp_path):
    g, _ = make(tmp_path)
    g.set(mode="single", colour="red", where="foot", surface="white")
    t = g.target()
    watch(g, arena_image())
    info = g.info()
    assert info["arena"]["found"] and info["cube"] is None and "off_cm" not in info["target"]
    watch(g, arena_image(cube=(t["x"] + 6, t["y"])))
    info = g.info()
    assert abs(info["cube"]["x"] - (t["x"] + 6)) < 0.8 and info["target"]["on_target"] is False and 5 < info["target"]["off_cm"] < 7
    watch(g, arena_image(cube=(t["x"], t["y"])))
    info = g.info()
    assert info["target"]["on_target"] is True and info["cube"]["source"] == "camera"
    M = np.array(info["arena"]["cm_to_image"])
    p = M @ np.array([0, 0, 1.0]); p = p[:2] / p[2]       # the white/blue corner, as a share of the image
    assert 0.2 < p[0] < 0.5 and 0.1 < p[1] < 0.3
    g.recording_started(); g.recording_stopped()
    meta = g.demo_saved("s21_x", "d.h5")
    row = meta["placements"][0]
    assert row["source"] == "camera" and row["off_cm"] <= P.ON_TARGET_CM and row["target"] == 1 and meta["floor_cm"] == list(P.FLOOR_CM)
    assert g.info(session="s21_x")["counts"]["session"] == 1 and g.info(session="other")["counts"]["session"] == 0


def test_covered_edge_is_carried_along_when_the_arena_moves(tmp_path):
    g, _ = make(tmp_path)
    g.set(mode="single", colour="blue", where="wood")
    watch(g, arena_image(cube=(13, 16), colour="blue"))
    assert abs(g.info()["cube"]["x"] - 13) < 0.8
    watch(g, arena_image(cube=(13, 16), colour="blue", shift=(14, 6), hide="white"), seconds=3.0)   # arena pushed aside, arm over the white edge
    c = g.info()["cube"]
    assert abs(c["x"] - 13) < 1.2 and abs(c["y"] - 16) < 1.2      # still the same place in the arena


def test_own_colour_surface_needs_a_click(tmp_path):
    g, _ = make(tmp_path)
    g.set(mode="single", colour="blue", where="surface", surface="blue")
    t = g.target()
    with pytest.raises(P.PlacementError):
        g.click(0.5, 0.5)                                 # before the arena was seen
    watch(g, arena_image(cube=(t["x"], t["y"]), colour="blue"))
    assert g.info()["cube"] is None                       # blue on blue: not found by colour
    a = g.arena.to_px(t["x"], t["y"])
    g.click(a[0] / 480, a[1] / 270)
    info = g.info()
    assert info["cube"]["source"] == "click" and info["target"]["on_target"]
    g.recording_started(); g.recording_stopped()
    assert g.demo_saved("s21_x", "d.h5")["placements"][0]["source"] == "click"
    assert g.info()["cube"] is None                       # the click belongs to that demo only


def test_continuous_run_logs_resting_places(tmp_path):
    g, _ = make(tmp_path)
    g.set(mode="continuous", colour="yellow")
    assert g.target() is None
    watch(g, arena_image(cube=(8, 10), colour="yellow"))
    g.recording_started()
    for spot in [(8, 10), (18, 22), (18.5, 22.3), (10, 27)]:    # the third is the same place as the second
        watch(g, arena_image(cube=spot, colour="yellow"))
        watch(g, arena_image(), seconds=0.6)              # hidden by the hand in between
    g.recording_stopped()
    watch(g, arena_image(cube=(20, 5), colour="yellow"))  # after the stop: not part of the run
    rows = g.demo_saved("s23_x", "run.h5")["placements"]
    assert len(rows) == 3 and [r["mode"] for r in rows] == ["continuous"] * 3
    assert abs(rows[1]["x"] - 18) < 1 and abs(rows[2]["y"] - 27) < 1
    assert g.target() is None and len(g.points("yellow")) == 3


# -- the server, with a stand-in for its ROS node ------------------------------------------------
@pytest.fixture(scope="module")
def S():
    pytest.importorskip("fastapi")
    ws = Path(tempfile.mkdtemp(prefix="ape_placement_ws_"))
    (ws / "data" / "raw" / "s21_test").mkdir(parents=True)
    (ws / "policies").mkdir()
    os.environ.update(RWR_WS=str(ws), APE_SETTINGS_FILE=str(ws / "ape_settings.json"))
    sys.argv = ["server.py"]
    import server
    server.operate.dataset = "s21_test"
    server.operate.stop_tail = False   # tail on by default since 2026-12-01; these tests stop and save at once
    server.bg.wake = lambda: None
    server.bg.suspend_now = lambda: None
    server.station.register = lambda session, labels, **kw: ""
    return server


def test_server_flow(S):
    from fastapi.testclient import TestClient
    import time

    class Fake(S.RosMonitor):
        def __init__(self):
            real = S.threading.Thread
            S.threading.Thread = lambda *a, **k: type("NoThread", (), {"start": lambda self: None})()
            try:
                super().__init__()
            finally:
                S.threading.Thread = real
            self.image = arena_image()

        def ready(self, key):
            return True

        def call(self, key, data=None, timeout=5.0):
            if key == "rec_save":
                (S.RAW / S.operate.dataset / "20261130_120000.h5").write_bytes(b"h5")
            return True, ""

        def frame_bgr(self, cam, width=480):
            return self.image

        def info(self):
            return {**super().info(), "robot": {"mode": "ready"}}

    S.monitor = Fake()
    c = TestClient(S.app)
    post = lambda path, body=None: c.post(path, json=body or {})
    st = c.get("/api/status").json()
    assert "placement" in st["features"] and st["placement"]["mode"] == "off" and st["placement"]["target"] is None
    static = c.get("/api/placement/static").json()
    assert static["sides"] == ["red", "blue", "yellow", "white"] and isinstance(static["grasps"], list)

    assert post("/api/placement/set", {"mode": "nonsense"}).status_code == 409
    r = post("/api/placement/set", {"mode": "single", "colour": "red", "where": "foot", "surface": "white"})
    assert r.status_code == 200
    t = r.json()["placement"]["target"]
    assert t["index"] == 0 and t["of"] == 8
    S.monitor.image = arena_image(cube=(t["x"], t["y"]))
    for _ in range(5):                                    # what placement_watch does, by hand
        S.guide.clock = time.time
        S.guide.observe(S.monitor.frame_bgr("x")); time.sleep(0.3)
    st = c.get("/api/status").json()["placement"]
    assert st["arena"]["found"] and st["target"]["on_target"]

    S.operate.rec_start()
    assert post("/api/placement/skip").status_code == 409 and post("/api/placement/set", {"colour": "blue"}).status_code == 409
    S.operate.rec_stop(); S.operate.rec_save({"colour": "red"}); time.sleep(0.6)
    meta = json.loads((S.RAW / "s21_test" / "20261130_120000.meta.json").read_text())
    row = meta["placement"]["placements"][0]
    assert row["where"] == "foot" and row["surface"] == "white" and row["source"] == "camera" and row["off_cm"] <= 1.5
    st = c.get("/api/status").json()["placement"]
    assert st["target"]["index"] == 1 and st["counts"]["session"] == 1 and st["targets"][0]["done"] is True
    rows = list(csv.DictReader(open(S.DATA / "placements.csv")))
    assert rows[0]["session"] == "s21_test" and rows[0]["demo"] == "20261130_120000.h5"

    S.operate.rec_start(); S.operate.rec_stop(); S.operate.rec_discard()      # discarded: target stays, nothing logged
    assert c.get("/api/status").json()["placement"]["target"]["index"] == 1
    assert len(list(csv.DictReader(open(S.DATA / "placements.csv")))) == 1
    assert post("/api/placement/skip").json()["placement"]["target"]["index"] == 2
    assert post("/api/placement/back").json()["placement"]["target"]["index"] == 1
    assert post("/api/placement/click", {"u": 0.5, "v": 0.5}).json()["placement"]["cube"]["source"] == "click"
    assert post("/api/placement/set", {"mode": "off"}).json()["placement"]["target"] is None
