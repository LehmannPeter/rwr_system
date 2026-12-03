"""Demos recorded with live_archive (src/logger/live_archive.py): no raw .h5, the archive is the demo. Without ROS and
without a Training machine: the server with a stand-in for its ROS node, whose "rec_save" builds a small live archive
the way the logger does; a local folder stands in for the Training machine.
Run from ape_ui/ (fastapi, h5py, numpy, ffmpeg and rsync >= 3.2.3 needed):
    RWR_DATA_TOOL=<rwr_il>/scripts/rwr_data.py python -m pytest -q tests/test_live_archive.py
RWR_DATA_TOOL must be an rwr_il whose scan knows live archives (since 2026-12-03); the manifest checks are skipped
without it.
"""
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
SES = "s98_2026-12-03_live"
STEM = "20261203_180000"


def make_live_archive(S, stem):
    """What the logger does on save with live_archive: camera frames through LiveVideo, the other topics as the
    converter writes them, then build_archive (pending until APE's finalize)."""
    import h5py
    sys.path.insert(0, str(HERE.parent.parent / "src" / "logger"))
    import live_archive as LA
    from video_archive_common import find_ffmpeg
    ff = find_ffmpeg()
    arc = S.station.data / "archive" / SES
    t0 = 1_800_000_000_000_000_000
    cams = {}
    for i, cam in enumerate(("/oakd_front_view/color", "/oakd_wrist_view/color")):
        lv = LA.LiveVideo(ff, arc / ".live_recording" / f"{cam.split('/')[1]}.mp4", threads=2)
        y, x = np.mgrid[0:180, 0:320]
        for k in range(60):
            a = np.stack([x * 255 // 320, y * 255 // 180, np.full_like(x, 40 * i)], -1).astype(np.uint8)
            a[60:100, (k * 4) % 280:(k * 4) % 280 + 40] = 255
            assert lv.push(t0 + int(k * 1e9 / 30), 320, 180, "bgr8", 320 * 3, a.tobytes())
        assert lv.finish() == ""
        cams[cam] = lv
    other = arc / f".{stem}.other.h5"
    with h5py.File(other, "w") as h:
        g = h.create_group("/right/arm/end_effector_pose")
        for k in range(100):
            g.create_dataset(str(t0 + k * 20_000_000), data=[0.4, 0.0, 0.3, 0, 0, 0, 1.0])
    return LA.build_archive(other, cams, arc, stem, ff, threads=2)


@pytest.fixture(scope="module")
def S():
    ws = Path(tempfile.mkdtemp(prefix="ape_live_ws_"))
    (ws / "data" / "raw" / SES).mkdir(parents=True)   # the logger creates the session folder; no .h5 goes in it
    os.environ.update(RWR_WS=str(ws), APE_SETTINGS_FILE=str(ws / "ape_settings.json"),
                      APE_START_POSE_FILE=str(ws / "start_pose.json"), APE_CENTER_ADJUST_FILE=str(ws / "center.json"),
                      APE_ARCHIVE_REQUIRE_HF_BACKUP="0", APE_LIVE_ARCHIVE="1")
    os.environ.setdefault("APE_ARCHIVE_HOST", "ape-test-no-such-host")   # never the real Training machine
    sys.argv = ["server.py"]
    import server
    from test_tail_drop import fake_monitor
    server.operate.dataset = SES
    server.bg.wake = lambda: None
    server.bg.suspend_now = lambda: None
    mon = fake_monitor(server)
    real_call = mon.call

    def call(key, data=None, timeout=5.0):
        if key == "rec_save":
            make_live_archive(server, STEM)
            mon.calls.append((key, time.time()))
            return True, ""
        return real_call(key, data, timeout)
    mon.call = call
    server.monitor = mon
    return server


def local_job(S, action):
    """archive_job.py with a local folder as the Training machine (no --host, no after-transfer step)."""
    args, out, skip = S.station._archive_job_args(action, SES), [], False
    for a in args:
        if skip:
            skip = False
        elif a in ("--host", "--after-transfer"):
            skip = True
        else:
            out.append(a)
    out += ["--local-dest", str(S.WORKSPACE / "training_machine")]
    return subprocess.run(out, capture_output=True, text=True, timeout=300)


def test_launch_argument(S):
    assert S.archive_settings()["live_archive"] is True


def test_save_register_finalize(S):
    S.operate.rec, S.operate.stop_info = "review", {}
    S.operate.rec_save({"colour": "red", "arena": "a0", "description": "live test"})
    end = time.time() + 120
    while S.operate.rec != "idle" and time.time() < end:
        time.sleep(0.1)
    assert S.operate.rec == "idle"
    assert S.operate.last_saved == f"{STEM}.h5", S.operate.message
    arc = S.station.data / "archive" / SES
    meta = S.RAW / SES / f"{STEM}.meta.json"
    assert meta.is_file(), "APE writes the .meta.json into the raw session folder as for any demo"
    summary = json.loads((arc / f"{STEM}.archive.json").read_text())
    assert summary["live"] and summary["ok"], summary
    assert f"{STEM}.meta.json" in summary["files"] and (arc / f"{STEM}.meta.json").is_file(), "finalize copied the meta.json in"
    assert not (arc / f"{STEM}.archive.pending.json").exists()
    assert not list((S.RAW / SES).glob("*.h5")), "no raw .h5"
    assert [f["name"] for f in S.operate.files()] == [f"{STEM}.h5"]


@pytest.mark.skipif(not os.environ.get("RWR_DATA_TOOL"), reason="needs RWR_DATA_TOOL (rwr_il with live archive scan)")
def test_manifest_row(S):
    import csv
    rows = [r for r in csv.DictReader(open(S.station.data / "manifest.csv")) if r["session"] == SES]
    assert [(r["file"], r["colour"], r["arena_pose"], r["description"]) for r in rows] == [(f"{STEM}.h5", "red", "a0", "live test")], rows


def test_demo_list_and_player(S):
    listing = next(x for x in S.station.list_datasets(S.bg.info()) if x["name"] == SES)
    m = {x["name"]: x for x in listing["demos"]}[STEM]
    assert m["raw_gb"] is None and m["archive"]["state"] in ("archived", "verified"), m
    assert m["viewable"], m


def test_background_copies_it(S):
    S.station.copy_enabled = lambda: True
    live = S.bg._live_files()
    assert (SES, S.station.data / "archive" / SES / f"{STEM}.h5") in live
    st = json.loads((S.station.archive_status / SES / f"{STEM}.json").read_text())
    assert st["archive"]["ok"] is True, st
    assert S.bg._to_copy(S.bg._raw_files() + live, S.station.discarded()) == (SES, [STEM])


def test_transfer_verify_clear(S):
    r = local_job(S, "transfer")
    assert r.returncode == 0, r.stdout[-800:] + r.stderr[-400:]
    dest = S.WORKSPACE / "training_machine" / "archive" / SES
    assert {f.name for f in dest.iterdir()} >= {f"{STEM}.h5", f"{STEM}.archive.json", f"{STEM}.meta.json",
                                               f"{STEM}.oakd_front_view.mp4", f"{STEM}.oakd_wrist_view.mp4"}
    st = json.loads((S.station.archive_status / SES / f"{STEM}.json").read_text())
    assert st["verified"]["ok"], st
    r = local_job(S, "clear")
    assert r.returncode == 0, r.stdout[-800:]
    assert (S.station.data / "archive" / SES / f"{STEM}.archive.json").is_file(), "the archive stays on this PC"
    assert S.bg._to_copy(S.bg._raw_files() + S.bg._live_files(), S.station.discarded()) is None, "verified: not copied again"


def test_saving_guard_and_late_finalize(S):
    arc = S.station.data / "archive" / SES
    (arc / ".20261203_190000.partial").mkdir()
    S.operate.rec = "idle"
    assert "20261203_190000.partial" in S._logger_saving()
    (arc / ".20261203_190000.partial").rmdir()
    assert S._logger_saving() == ""
    # a live archive whose .meta.json never came (recorded without APE): the background completes it after a while
    make_live_archive(S, "20261203_191500")
    pending = arc / "20261203_191500.archive.pending.json"
    old = time.time() - 600
    os.utime(pending, (old, old))
    S.bg._live_files()
    assert (arc / "20261203_191500.archive.json").is_file() and not pending.exists()
