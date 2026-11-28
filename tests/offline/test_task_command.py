"""Target-colour command (bonus subtask 2.3): text parsing and the one-hot vector in the synchronised files.

Needs no ROS: python -m pytest -q tests/offline/test_task_command.py (from the repo root, with h5py, scipy, cv2, yaml).
"""
import sys
from pathlib import Path

import h5py
import numpy as np
import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "logger"))
sys.path.insert(0, str(REPO / "src" / "common"))
from syncronize_data import sample_and_sync_h5  # noqa: E402
from task_command import COLOURS, one_hot, parse_colour  # noqa: E402

CFG = yaml.safe_load((REPO / "experiments/cfgs/logger/datacollection_right.yaml").read_text())
S = 1_000_000_000


@pytest.mark.parametrize("text, colour", [
    ("blue", "blue"), ("Pick the RED cube.", "red"), ("yellow!", "yellow"), ("  bLuE ", "blue"),
    ("red or blue", None), ("reddish", None), ("", None), (None, None), ("green", None),
    ("the red cube, red", "red"),
])
def test_parse_colour(text, colour):
    assert parse_colour(text) == colour


def test_one_hot_order():
    assert COLOURS == ("red", "blue", "yellow")
    assert one_hot("blue") == [0.0, 1.0, 0.0]
    assert one_hot(None) == [0.0, 0.0, 0.0]


def _raw(path, commands=None, old_description=None):
    """A minimal raw recording: arm pose and command, hand, 3 s at 50 Hz, plus the command texts."""
    t = 100 * S + np.arange(0, 3 * S, S // 50)
    with h5py.File(path, "w") as h:
        for topic in ("/right/arm/end_effector_pose", "/right/arm/end_effector_pose_cmd"):
            g = h.create_group(topic)
            for ts in t:
                g.create_dataset(str(ts), data=[0.4, 0.0, 0.3, 0.0, 0.0, 0.0, 1.0])
        for topic in ("/right/hand/joint_position_from_motor", "/right/hand/policy_output"):
            g = h.create_group(topic)
            for ts in t:
                g.create_dataset(str(ts), data=np.zeros(17, dtype=np.float32))
        if commands:
            g = h.create_group("/task_description")
            for ts, text in commands:
                g.create_dataset(str(ts), data=text)
        if old_description is not None:
            h.create_group("/task_description").create_dataset("description", data=old_description)
    return t


def _sync(tmp_path, raw):
    out = tmp_path / "out.h5"
    sample_and_sync_h5(CFG["keys_and_topics"], CFG["topics_and_types"], str(raw), str(out), 10, False, None)
    return h5py.File(out, "r")


def test_command_becomes_one_hot_per_frame(tmp_path):
    raw = tmp_path / "raw.h5"
    t0 = 100 * S
    # first message 0.15 s after the start (APE publishes every 0.2 s), a change to yellow at 1.5 s, one unparseable text
    _raw(raw, [(t0 + int(0.15 * S), "blue"), (t0 + int(0.35 * S), "blue"), (t0 + int(1.5 * S), "yellow"),
               (t0 + int(2.2 * S), "yellow"), (t0 + int(2.4 * S), "nonsense")])
    with _sync(tmp_path, raw) as h:
        x = h["observations/task_onehot"][:]
        ts = h["timestamps"][:]
        assert list(h["observations/task_onehot"].attrs["classes"]) == list(COLOURS)
        assert x.dtype == np.float32 and x.shape == (len(ts), 3)
        rel = (ts - t0) / S
        # the text topic does not shorten the shared interval: frames start with the motion streams
        assert rel[0] == 0.0
        assert (x[rel < 1.5] == [0, 1, 0]).all()             # before the first message: the first command
        assert (x[(rel >= 1.5) & (rel < 2.4)] == [0, 0, 1]).all()
        assert (x[rel >= 2.4] == 0).all()                    # a text naming no single colour: zeros
        assert "observations/right/qpos_arm" in h


def test_recording_without_command_has_no_key(tmp_path):
    raw = tmp_path / "raw.h5"
    _raw(raw)
    with _sync(tmp_path, raw) as h:
        assert "observations/task_onehot" not in h
        assert "observations/right/qpos_hand" in h


def test_old_single_description_is_still_read(tmp_path):
    raw = tmp_path / "raw.h5"
    _raw(raw, old_description="pick the red cube")
    with _sync(tmp_path, raw) as h:
        assert h["observations/task_onehot"][()] == b"pick the red cube"
