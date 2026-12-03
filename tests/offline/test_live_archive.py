"""src/logger/live_archive.py against encode_archive.py: the same frames, once encoded from a raw recording and once
live (as the logger pushes them, bgr8), must give the same archive layout, the same timestamps, the same quality after
reconstruct_raw.py (what the Training machine runs), and identical other topics. No ROS; needs h5py, numpy, ffmpeg.
    python -m pytest -q tests/offline/test_live_archive.py
(with ROS's pytest plugins installed: PYTEST_DISABLE_PLUGIN_AUTOLOAD=1)"""
import json
import subprocess
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest

LOGGER = Path(__file__).resolve().parents[2] / "src" / "logger"
sys.path.insert(0, str(LOGGER))
import encode_archive as EA  # noqa: E402
import live_archive as LA  # noqa: E402
import video_archive_common as V  # noqa: E402

CAMS = ("/oakd_front_view/color", "/oakd_wrist_view/color")
N, H, W = 60, 180, 320


def frame(cam_i, k):
    """Smooth, camera-like content with a moving block (noise is unrealistically hard to encode)."""
    y, x = np.mgrid[0:H, 0:W]
    a = np.stack([x * 255 // W, y * 255 // H, (x + y + 40 * cam_i) * 255 // (H + W + 80)], -1).astype(np.uint8)
    a[60:100, (k * 4) % (W - 40):(k * 4) % (W - 40) + 40] = 255
    return a


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    d = tmp_path_factory.mktemp("live_archive")
    ff = V.find_ffmpeg()
    t0 = 1_800_000_000_000_000_000
    stamps = {c: [t0 + i * 3_000_000 + int(k * 1e9 / 30) for k in range(N)] for i, c in enumerate(CAMS)}
    other = {"/right/arm/end_effector_pose": [(t0 + k * 20_000_000, [0.4, 0.01 * k, 0.3, 0, 0, 0, 1.0]) for k in range(100)],
             "/oakd_front_view/intrinsics": [(t0, np.eye(3))]}
    # a raw recording in the logger's layout (images RGB, as bag2h5_converter writes them)
    with h5py.File(d / "rec.h5", "w") as raw:
        for i, c in enumerate(CAMS):
            g = raw.create_group(c)
            for k, t in enumerate(stamps[c]):
                g.create_dataset(str(t), data=frame(i, k))
        for topic, rows in other.items():
            g = raw.require_group(topic)
            for t, v in rows:
                g.create_dataset(str(t), data=v)
        raw["/oakd_front_view/intrinsics"].attrs["distortion"] = [0.1, 0.0]
    sa = EA.encode_file(d / "rec.h5", d / "A", ff, threads=2)
    # live: the other topics as the converter writes them, the frames as the camera sends them (bgr8)
    (d / "B").mkdir()
    with h5py.File(d / "other.h5", "w") as o:
        for topic, rows in other.items():
            g = o.require_group(topic)
            for t, v in rows:
                g.create_dataset(str(t), data=v)
        o["/oakd_front_view/intrinsics"].attrs["distortion"] = [0.1, 0.0]
    lives = {}
    for i, c in enumerate(CAMS):
        lv = LA.LiveVideo(ff, d / "B" / ".live" / f"{V.camera_slug(c)}.mp4", threads=2)
        for k, t in enumerate(stamps[c]):
            assert lv.push(t, W, H, "bgr8", W * 3, np.ascontiguousarray(frame(i, k)[..., ::-1]).tobytes())
        assert lv.finish() == ""
        lives[c] = lv
    sb = LA.build_archive(d / "other.h5", lives, d / "B", "rec", ff, threads=2)
    (d / "rawdir").mkdir()
    (d / "rawdir" / "rec.meta.json").write_text(json.dumps({"labels": {"colour": "red"}}))
    pending_before = (d / "B" / "rec.archive.pending.json").is_file() and not (d / "B" / "rec.archive.json").exists()
    fb = LA.finalize(d / "B", "rec", d / "rawdir")
    for x in "AB":
        subprocess.run([sys.executable, str(LOGGER / "reconstruct_raw.py"), str(d / x / "rec.h5"), "-o", str(d / f"R{x}")], check=True,
                       capture_output=True)
    return d, sa, sb, fb, pending_before


def test_both_archives_ok(built):
    _, sa, sb, fb, pending_before = built
    assert sa["ok"] and sb["ok"], (sa["errors"], sb["errors"])
    assert fb["live"] and "rec.meta.json" in fb["files"]
    assert pending_before, "a live archive is pending (no .archive.json) until finalize()"
    assert all(v["frames"] == N and v["frames_decoded"] == N and v["frames_dropped"] == 0 for v in sb["cameras"].values())


def test_same_layout(built):
    d = built[0]
    with h5py.File(d / "A" / "rec.h5") as a, h5py.File(d / "B" / "rec.h5") as b:
        pa, pb = [], []
        a.visit(pa.append)
        b.visit(pb.append)
        assert sorted(pa) == sorted(pb)
        for c in CAMS:
            ea, eb = a[V.ARCHIVE_GROUP][V.camera_slug(c)], b[V.ARCHIVE_GROUP][V.camera_slug(c)]
            assert set(ea.attrs) == set(eb.attrs)
            for k in ea.attrs:
                assert np.array_equal(np.asarray(ea.attrs[k]), np.asarray(eb.attrs[k])), k
            assert np.array_equal(ea["timestamps"][()], eb["timestamps"][()])


def test_same_after_reconstruction(built):
    d = built[0]
    with h5py.File(d / "rec.h5") as o, h5py.File(d / "RA" / "rec.h5") as ra, h5py.File(d / "RB" / "rec.h5") as rb:
        for c in CAMS:
            names = V.sorted_names(o[c])
            assert V.sorted_names(rb[c]) == names
            pa = np.mean([V.psnr(o[c][n][()], ra[c][n][()]) for n in names])
            pb = np.mean([V.psnr(o[c][n][()], rb[c][n][()]) for n in names])
            assert pb > 40 and abs(pa - pb) < 0.1, (c, pa, pb)
        for t in V.message_groups(ra):
            if t not in CAMS:
                assert all(np.array_equal(ra[t][n][()], rb[t][n][()]) for n in ra[t])
                assert dict(ra[t].attrs).keys() == dict(rb[t].attrs).keys()


def test_queue_full_drops_and_counts(tmp_path):
    """An encoder that cannot keep up drops frames instead of blocking the recording, and counts them."""
    lv = LA.LiveVideo(V.find_ffmpeg(), tmp_path / "x.mp4", queue_frames=2, threads=1)
    taken = sum(lv.push(1_000 + k, W, H, "rgb8", W * 3, frame(0, k).tobytes()) for k in range(200))
    assert lv.finish() == ""
    assert taken == len(lv.timestamps) and lv.dropped == 200 - taken
    assert lv.dropped > 0, "200 frames pushed at once into a 2-frame queue: some must be dropped"


def test_bad_encoding_is_refused(tmp_path):
    lv = LA.LiveVideo(V.find_ffmpeg(), tmp_path / "x.mp4")
    assert not lv.push(1, W, H, "mono16", W * 2, b"\0" * (W * H * 2))
    assert "not supported" in lv.finish()
