"""Station check (station_check.py): config files to confirm, cameras, controller parameters, code state. No ROS.

Run from ape_ui/ with fastapi, httpx and pytest importable:
    python -m pytest -q tests/test_station_check.py
"""
import csv
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import station_check as SC  # noqa: E402

STD = json.loads((SC.STANDARD_DIR / "standard.json").read_text())


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def make(tmp_path, clock=None):
    """A StationCheck whose live files are copies of the standard ones in tmp_path/live."""
    live = tmp_path / "live"
    live.mkdir()
    paths = {}
    for key, ref in STD["files"].items():
        shutil.copy(SC.STANDARD_DIR / ref["file"], live / ref["file"])
        paths[key] = live / ref["file"]
    conf = SC.Confirmations(tmp_path / "confirmed.json", tmp_path / "log.csv")
    return SC.StationCheck(paths, conf, clock=clock or Clock(), references=SC.References(tmp_path / "reference")), paths


def test_standard_matches_what_the_demos_logged():
    # sha256 of the texts in every s02-s20 demo's .meta.json (first 12 hex digits, checked 2026-11-30)
    want = {"retargeter_cfgs": "79682e3aab81", "mano_adjustment": "bc679e80ad16", "hand_config": "10c48e2f662f", "hand_calibration": "3222e94899fa"}
    for key, ref in STD["files"].items():
        text = (SC.STANDARD_DIR / ref["file"]).read_text()
        assert SC.sha256_text(text) == ref["sha256"] and ref["sha256"][:12] == want[key]
    repo = HERE.parent.parent / "experiments/cfgs/retargeter"
    for key in ("retargeter_cfgs", "mano_adjustment"):   # the committed retargeter files are the recorded ones
        assert SC.sha256_text((repo / STD["files"][key]["file"]).read_text()) == STD["files"][key]["sha256"]


def test_no_station_address_in_the_standard():
    import re
    for f in SC.STANDARD_DIR.iterdir():
        assert not re.search(r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", f.read_text().replace('"', " ")), f


def test_unchanged_station_has_no_items(tmp_path):
    sc, _ = make(tmp_path)
    assert sc.items() == [] and sc.blocking() == []
    assert all(f["state"] == "same" for f in sc.files())


def test_changed_file_must_be_confirmed_once_per_content(tmp_path):
    sc, paths = make(tmp_path)
    p = paths["hand_calibration"]
    p.write_text(p.read_text().replace("1: 0.01595339775085449", "1: 0.0161"))
    [item] = sc.blocking()
    assert item["key"] == "file:hand_calibration" and item["level"] == "confirm"
    assert item["diff"] == ["-  1: 0.01595339775085449", "+  1: 0.0161"]
    entry = sc.confirm("hand_calibration", "recalibrated after a tendon change")
    assert sc.blocking() == []
    [item] = sc.items()
    assert item["level"] == "confirmed" and entry["at"] in item["title"] and "tendon" in item["detail"]
    rows = list(csv.DictReader(open(tmp_path / "log.csv")))
    assert len(rows) == 1 and rows[0]["key"] == "hand_calibration" and rows[0]["note"].startswith("recalibrated") and rows[0]["action"] == "confirm"
    p.write_text(p.read_text().replace("1: 0.0161", "1: 0.0162"))   # changed again: ask again
    assert [i["key"] for i in sc.blocking()] == ["file:hand_calibration"]
    shutil.copy(SC.STANDARD_DIR / STD["files"]["hand_calibration"]["file"], p)   # put back: nothing left
    assert sc.items() == []
    with pytest.raises(ValueError):
        sc.confirm("hand_calibration")


def test_adopt_as_new_reference_keeps_history(tmp_path):
    sc, paths = make(tmp_path)
    p = paths["hand_calibration"]
    original = p.read_text()
    first = original.replace("1: 0.01595339775085449", "1: 0.0161")
    p.write_text(first)
    with pytest.raises(ValueError, match="note"):
        sc.adopt("hand_calibration", "   ")                       # the note is required
    assert [i["level"] for i in sc.items()] == ["confirm"]
    e1 = sc.adopt("hand_calibration", "recalibrated 1 Dec, new tendons")
    assert sc.items() == [] and sc.blocking() == []               # the changed file is the reference now
    f = next(x for x in sc.files() if x["key"] == "hand_calibration")
    assert f["state"] == "same" and f["original"] is False and "adopted" in f["reference"] and "new tendons" in f["reference"]
    assert sc.meta()["files"]["hand_calibration"]["reference_sha256"] == e1["sha256"][:16]
    # the original file is now the odd one out, and the diff is against the adopted reference
    p.write_text(original)
    [item] = sc.blocking()
    assert item["diff"] == ["-  1: 0.0161", "+  1: 0.01595339775085449"] and "the reference adopted" in item["detail"]
    # a second adoption: both stay in the history, each with the reference it replaced, and their texts are kept
    second = original.replace("1: 0.01595339775085449", "1: 0.0162")
    p.write_text(second)
    e2 = sc.adopt("hand_calibration", "second recalibration")
    hist = sc.refs.history("hand_calibration")
    assert [h["sha256"] for h in hist] == [e1["sha256"], e2["sha256"]]
    assert hist[0]["replaces_sha256"] == STD["files"]["hand_calibration"]["sha256"] and hist[1]["replaces_sha256"] == e1["sha256"]
    assert (tmp_path / "reference" / hist[0]["file"]).read_text() == first
    assert (tmp_path / "reference" / hist[1]["file"]).read_text() == second
    assert (SC.STANDARD_DIR / STD["files"]["hand_calibration"]["file"]).read_text() == original   # the repo standard is untouched
    rows = list(csv.DictReader(open(tmp_path / "log.csv")))
    assert [r["action"] for r in rows] == ["adopt", "adopt"] and rows[0]["note"].startswith("recalibrated 1 Dec")
    assert rows[1]["reference_sha256"] == e1["sha256"][:16] and rows[1]["new_sha256"] == e2["sha256"][:16]
    with pytest.raises(ValueError):
        sc.adopt("hand_calibration", "again")                     # nothing differs any more
    # a damaged copy of the adopted reference never counts: the repo standard is used again
    (tmp_path / "reference" / hist[1]["file"]).write_text("garbage")
    assert next(x for x in sc.files() if x["key"] == "hand_calibration")["original"] is True


def test_missing_file_warns_but_does_not_block(tmp_path):
    sc, paths = make(tmp_path)
    paths["retargeter_cfgs"].unlink()
    [item] = sc.items()
    assert item["level"] == "warn" and "cannot be read" in item["detail"] and sc.blocking() == []


def test_cameras(tmp_path):
    clock = Clock()
    sc, _ = make(tmp_path, clock)
    f, w = STD["cameras"]["oakd_front_view"], STD["cameras"]["oakd_wrist_view"]
    sc.feed_intrinsics("oakd_front_view", f["fx"], f["fy"], f["cx"], f["cy"] + 0.2)   # within 0.5 px
    sc.feed_intrinsics("oakd_wrist_view", w["fx"], w["fy"], w["cx"], w["cy"])
    for cam in ("oakd_front_view", "oakd_wrist_view"):
        sc.feed_frame(cam, 960, 540)
        for i in range(6):
            clock.t = 1000 + i
            sc.feed_rate(cam, 30.0)
    assert sc.items() == []
    # the two cameras plugged in the other way round
    sc.feed_intrinsics("oakd_front_view", w["fx"], w["fy"], w["cx"], w["cy"])
    sc.feed_intrinsics("oakd_wrist_view", f["fx"], f["fy"], f["cx"], f["cy"])
    items = {i["key"]: i for i in sc.items()}
    assert "swapped" in items["camera:oakd_front_view"]["detail"] and "swapped" in items["camera:oakd_wrist_view"]["detail"]
    assert all(i["level"] == "warn" for i in items.values())
    # another device, another size, too slow
    for i in range(6):
        clock.t = 1040 + i     # the 30 Hz readings above are out of the 30 s window by now
        sc.feed_rate("oakd_front_view", 15.0)
        sc.feed_rate("oakd_wrist_view", 30.0)
    sc.feed_intrinsics("oakd_front_view", 800.0, 800.0, 480.0, 270.0)
    sc.feed_intrinsics("oakd_wrist_view", w["fx"], w["fy"], w["cx"], w["cy"])
    sc.feed_frame("oakd_front_view", 1920, 1080)
    sc.feed_frame("oakd_wrist_view", 960, 540)
    [item] = sc.items()
    assert "another device" in item["detail"] and "1920x1080" in item["detail"] and "15 images per second" in item["detail"]
    clock.t = 1130   # nothing seen for a while: nothing is claimed
    assert sc.items() == []


def test_controller_parameters(tmp_path):
    std_dir = tmp_path / "std"
    shutil.copytree(SC.STANDARD_DIR, std_dir)
    std = json.loads((std_dir / "standard.json").read_text())
    import hashlib
    h = lambda v: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()[:16]
    std["controller"]["params"] = {"/paco/multi_mode_controller": {"k_gains": {"sha256": h([600.0, 600.0]), "value": [600.0, 600.0]},
                                                                   "robot_description": {"sha256": h("<robot/>")}}}
    (std_dir / "standard.json").write_text(json.dumps(std))
    sc = SC.StationCheck({}, SC.Confirmations(tmp_path / "c.json", tmp_path / "l.csv"), standard_dir=std_dir, clock=Clock())
    assert sc.controller_differences() is None
    sc.feed_controller({"nodes": {"/paco/multi_mode_controller": {"k_gains": [600.0, 600.0], "robot_description": "<robot/>"}}, "read_at": "x"})
    assert sc.controller_differences() == [] and sc.items() == []
    sc.feed_controller({"nodes": {"/paco/multi_mode_controller": {"k_gains": [300.0, 600.0], "robot_description": "<robot/>", "extra": 1}}})
    diff = sc.controller_differences()
    assert ("/paco/multi_mode_controller", "k_gains", "[600.0, 600.0] -> [300.0, 600.0]") in diff
    assert ("/paco/multi_mode_controller", "extra", "new") in diff
    [item] = sc.items()
    assert item["key"] == "controller" and item["level"] == "warn" and "k_gains" in item["detail"]
    sc.feed_controller({"nodes": {}, "problems": ["ROS is not available"]})   # a failed read changes nothing
    assert sc.controller_differences() == diff


def test_real_standard_has_the_controller_reference():
    params = STD["controller"]["params"]
    assert len(params) == 8 and sum(len(v) for v in params.values()) == 60
    assert "/paco/multi_mode_controller" in params


def test_code_state(tmp_path):
    sc, _ = make(tmp_path)
    sc.feed_code({"rwr_system": [], "rwr_il": []})
    assert sc.items() == []
    sc.feed_code({"rwr_system": ["ape_ui/server.py"], "rwr_il": []})
    [item] = sc.items()
    assert item["key"] == "code" and "ape_ui/server.py" in item["detail"] and item["level"] == "warn"


def test_meta(tmp_path):
    sc, paths = make(tmp_path)
    paths["hand_config"].write_text("changed: true\n")
    sc.confirm("hand_config")
    m = sc.meta()
    assert m["files"]["hand_config"]["state"] == "differs" and "confirmed_at" in m["files"]["hand_config"]
    assert m["files"]["retargeter_cfgs"] == {"state": "same", "sha256": STD["files"]["retargeter_cfgs"]["sha256"][:16]}
    assert m["controller_differences"] is None and [i["level"] for i in m["items"]] == ["confirmed"]
    json.dumps(m)   # goes into .meta.json and trial.json


# -- the server ----------------------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def S():
    ws = Path(tempfile.mkdtemp(prefix="ape_station_ws_"))
    (ws / "data" / "raw" / "syn_test").mkdir(parents=True)
    retarget = ws / "install/experiments/share/experiments/cfgs/retargeter"
    hand = ws / "install/hand_control/share/hand_control/orca/configs/orcahand_v2/right"
    retarget.mkdir(parents=True); hand.mkdir(parents=True)
    for key, ref in STD["files"].items():
        dest = {"retargeter_cfgs": retarget / ref["file"], "mano_adjustment": retarget / ref["file"],
                "hand_config": hand / "config.yaml", "hand_calibration": hand / "calibration.yaml"}[key]
        shutil.copy(SC.STANDARD_DIR / ref["file"], dest)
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
                (server.RAW / "syn_test" / "20261130_130000.h5").write_bytes(b"h5")
            return True, ""

    server.monitor = Fake()
    server.hand = hand
    return server


def test_server_guard_confirm_and_meta(S):
    from fastapi.testclient import TestClient
    c = TestClient(S.app)
    st = c.get("/api/status").json()
    assert st["station"]["items"] == []
    chk = st["station"]["check"]   # the raw values, for a look from the station
    assert {k: v["state"] for k, v in chk["files"].items()} == dict.fromkeys(STD["files"], "same")
    assert chk["controller_read_at"] is None and [c_["cam"] for c_ in chk["cameras"]] == ["oakd_front_view", "oakd_wrist_view"]
    cal = S.hand / "calibration.yaml"
    original = cal.read_text()
    cal.write_text(original + "# touched\n")
    try:
        items = c.get("/api/status").json()["station"]["items"]
        assert [i["level"] for i in items] == ["confirm"] and items[0]["diff"] == ["+# touched"]
        with pytest.raises(S.ControlError, match="Hand calibration changed"):
            S.operate.rec_start()
        with pytest.raises(S.ControlError, match="Confirm in the box"):
            S.operate.teleop_start(record=True)
        with pytest.raises(S.ControlError, match="a live policy run"):
            S._station_guard("a live policy run")
        assert c.post("/api/station/confirm", json={"key": "retargeter_cfgs"}).status_code == 409   # unchanged: nothing to confirm
        r = c.post("/api/station/confirm", json={"key": "hand_calibration", "note": "test"})
        assert r.status_code == 200 and [i["level"] for i in r.json()["items"]] == ["confirmed"]
        S.operate.rec_start(); time.sleep(0.1); S.operate.rec_stop()
        S.operate.rec_save({"colour": "red"})
        end = time.time() + 3
        while S.operate.rec != "idle" and time.time() < end:
            time.sleep(0.05)
        meta = json.loads((S.RAW / "syn_test" / "20261130_130000.meta.json").read_text())
        assert meta["station_check"]["files"]["hand_calibration"]["state"] == "differs"
        assert "confirmed_at" in meta["station_check"]["files"]["hand_calibration"]
        assert meta["hand_calibration_yaml"].endswith("# touched\n")   # the demo also carries the changed text itself
        rows = list(csv.DictReader(open(S.DATA / "station_check_log.csv")))
        assert rows[-1]["key"] == "hand_calibration" and rows[-1]["note"] == "test"
        # adopt over HTTP: needs a note; afterwards no item, and the next demo's meta names the reference
        assert c.post("/api/station/adopt", json={"key": "hand_calibration", "note": ""}).status_code == 409
        r = c.post("/api/station/adopt", json={"key": "hand_calibration", "note": "test adoption"})
        assert r.status_code == 200 and r.json()["items"] == []
        assert S.stcheck.meta()["files"]["hand_calibration"]["state"] == "same"
        assert (S.DATA / "station_reference" / r.json()["adopted"]["file"]).read_text() == original + "# touched\n"
        S.operate.rec_start(); S.operate.rec_stop(); S.operate.rec_discard()   # recording is allowed again
    finally:
        cal.write_text(original)
        shutil.rmtree(S.DATA / "station_reference", ignore_errors=True)
    assert c.get("/api/status").json()["station"]["items"] == []
