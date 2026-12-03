"""Record camera topics straight into the video archive (since 2026-12-03, logger parameter live_archive).

Without it the logger writes every camera frame uncompressed into its rosbag (two cameras at 30 fps: about
5.6 GB per minute), converts the bag into a raw .h5 of the same size when the demo is saved, and APE encodes that
into the archive afterwards (encode_archive.py). With it, each camera's frames go into an ffmpeg encoder while
they are recorded, with the archive's own settings (DEFAULT_VIDEO_ARGS), and only the other topics go into the bag.
On save the archive is put together in the layout encode_archive.py writes (see video_archive_common.py), so the
Training machine (reconstruct_raw.py, hf_backup_archive.py, dataset builds) cannot tell the two apart:

    <archive>/<session>/<stem>.h5              the bag's other topics (bag2h5_converter.py) + ARCHIVE_GROUP index
    <archive>/<session>/<stem>.<camera>.mp4    one video per camera
    <archive>/<session>/<stem>.archive.pending.json   the summary, until APE has written <stem>.meta.json
    <archive>/<session>/<stem>.archive.json    written by finalize() last, with the .meta.json copied in

What differs from an archive made from a raw recording:
- there is no raw .h5 (no "source_bytes"); the summary says "live": true;
- the check after encoding decodes each video completely (frame count) but compares only the frames kept for it
  (SAMPLES per camera, spread over the recording) with the originals, not every frame;
- an encoder that falls behind drops frames instead of slowing the recording down; they are counted
  ("frames_dropped") and missing from the video and from its timestamps, exactly as frames lost in transport.

Plain Python (numpy, h5py, ffmpeg); no ROS, so it can be tested on its own (tests/offline/test_live_archive.py).
"""
import json
import os
import queue
import shutil
import subprocess
import threading
import time
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))   # as encode_archive.py: also when imported as a package module
from video_archive_common import (ARCHIVE_GROUP, DEFAULT_VIDEO_ARGS, FORMAT_VERSION, FrameReader, camera_slug, psnr,
                                  sha256, write_json_atomic)

QUEUE_FRAMES = 90    # frames waiting for one encoder (3 s at 30 fps); more are dropped and counted
SAMPLES = 24         # frames per camera kept in memory for the quality check (about 37 MB at 960x540)
PENDING = ".archive.pending.json"
FINAL = ".archive.json"
PIX_FMTS = {"bgr8": "bgr24", "rgb8": "rgb24"}


class LiveVideo:
    """One camera topic encoded while it is recorded. push() never blocks: the frames go through a queue to a
    thread that writes them into ffmpeg. The encoder starts with the first frame (its size and encoding)."""

    def __init__(self, ffmpeg, path, fps=30, video_args=None, threads=4, queue_frames=QUEUE_FRAMES, samples=SAMPLES):
        self.ffmpeg, self.path, self.fps, self.threads = ffmpeg, Path(path), fps, threads
        self.video_args = list(video_args or DEFAULT_VIDEO_ARGS)
        self.queue = queue.Queue(maxsize=queue_frames)
        self.max_samples = samples
        self.proc = self.thread = None
        self.shape = self.encoding = None
        self.timestamps = []     # of the frames handed to the encoder, in order
        self.samples = []        # (frame index, RGB array) for the quality check
        self.stride = 30         # keep every stride-th frame; doubled whenever the list is full
        self.dropped = 0
        self.error = ""

    def _start(self, width, height, encoding):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [self.ffmpeg, "-nostdin", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", PIX_FMTS[encoding],
               "-s", f"{width}x{height}", "-r", str(self.fps), "-i", "-", *self.video_args, "-threads", str(self.threads),
               "-an", "-movflags", "+faststart", str(self.path)]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        self.thread = threading.Thread(target=self._write, daemon=True)
        self.thread.start()

    def push(self, timestamp, width, height, encoding, step, data):
        """One frame (a sensor_msgs/Image's fields). Returns False when it was not taken (dropped or unusable)."""
        if self.error:
            return False
        if self.proc is None:
            if encoding not in PIX_FMTS:
                self.error = f"image encoding {encoding!r} is not supported (only {', '.join(PIX_FMTS)})"
                return False
            self.shape, self.encoding = (height, width, 3), encoding
            self._start(width, height, encoding)
        if (height, width, 3) != self.shape or encoding != self.encoding:
            self.dropped += 1
            self.error = self.error or f"frame size or encoding changed to {width}x{height} {encoding}"
            return False
        if step != width * 3:   # rows padded: repack (the OAK-D images are not)
            data = np.frombuffer(data, np.uint8).reshape(height, step)[:, : width * 3].tobytes()
        try:
            self.queue.put_nowait(data)
        except queue.Full:
            self.dropped += 1
            return False
        i = len(self.timestamps)
        self.timestamps.append(int(timestamp))
        if i % self.stride == 0:
            frame = np.frombuffer(data, np.uint8).reshape(self.shape)
            self.samples.append((i, np.ascontiguousarray(frame[..., ::-1]) if encoding == "bgr8" else frame.copy()))
            if len(self.samples) >= self.max_samples:
                self.stride *= 2
                self.samples = [s for s in self.samples if s[0] % self.stride == 0]
        return True

    def _write(self):
        while True:
            data = self.queue.get()
            if data is None:
                return
            try:
                self.proc.stdin.write(data)
            except (BrokenPipeError, ValueError, OSError) as exc:
                self.error = self.error or f"the encoder stopped ({exc})"
                while self.queue.get() is not None:   # empty the queue so finish() is not left waiting
                    pass
                return

    def finish(self, timeout=120):
        """Wait until every queued frame is encoded and the video is closed. Returns an error text or ""."""
        if self.proc is None:
            return self.error or "no frame arrived"
        self.queue.put(None)
        self.thread.join(timeout)
        try:
            self.proc.stdin.close()
        except OSError:
            pass
        try:
            code = self.proc.wait(timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            code = "timeout"
        if code != 0 and not self.error:
            err = (self.proc.stderr.read() or b"").decode(errors="replace").strip()[-300:]
            self.error = f"ffmpeg ended with code {code}" + (f": {err}" if err else "")
        return self.error

    def abort(self):
        """Stop without a usable video (a discarded recording, a stopped logger)."""
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait()
        if self.thread is not None:
            try:
                self.queue.put_nowait(None)
            except queue.Full:
                pass
        self.path.unlink(missing_ok=True)


def _check(ffmpeg, video, cam, threads=4):
    """Decode the whole video: frame count, and PSNR of the kept frames against the originals."""
    h, w, _ = cam.shape
    reader = FrameReader(ffmpeg, video, w, h, threads)
    wanted = dict(cam.samples)
    values, count = [], 0
    try:
        while True:
            frame = reader.read()
            if frame is None:
                break
            if count in wanted:
                values.append(psnr(wanted[count], frame))
            count += 1
    finally:
        code, extra_bytes = reader.close()
    if code != 0:
        raise RuntimeError(f"ffmpeg could not decode {Path(video).name} (exit code {code})")
    finite = [v for v in values if np.isfinite(v)] or [99.0]
    return {"frames_decoded": count + extra_bytes // (w * h * 3), "psnr_mean": float(np.mean(finite)),
            "psnr_min": float(np.min(finite)), "psnr_frames": len(values)}


def build_archive(h5_path, cameras, out_dir, stem, ffmpeg, threads=4, min_psnr=30.0, seconds=None):
    """Put the archive together. h5_path: the bag's other topics as converted by bag2h5_converter (it gets the index
    and is moved). cameras: {topic: finished LiveVideo}. The files land in out_dir with <stem>.archive.pending.json;
    finalize() turns that into <stem>.archive.json. Returns the summary."""
    import h5py

    out_dir = Path(out_dir)
    work = out_dir / f".{stem}.partial"
    work.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    video_args = next((c.video_args for c in cameras.values()), list(DEFAULT_VIDEO_ARGS))
    summary = {"format_version": FORMAT_VERSION, "live": True, "source": None, "source_bytes": None,
               "video_args": video_args, "cameras": {}, "files": {}, "ok": False, "errors": []}
    try:
        shutil.move(str(h5_path), work / f"{stem}.h5")
        with h5py.File(work / f"{stem}.h5", "a") as dst:
            index = dst.require_group(ARCHIVE_GROUP)
            index.attrs["format_version"] = FORMAT_VERSION
            for topic, cam in sorted(cameras.items()):
                slug = camera_slug(topic)
                parent = topic.rstrip("/").rsplit("/", 1)[0]
                if parent:
                    dst.require_group(parent)   # encode_archive.py keeps the groups on the way to an image topic
                if cam.error or not cam.timestamps:
                    summary["errors"].append(f"{slug}: {cam.error or 'no frame arrived'}")
                    continue
                ts = np.array(cam.timestamps, dtype=np.int64)
                fps = int(round(1e9 / np.median(np.diff(ts)))) if len(ts) > 1 else cam.fps
                video = work / f"{stem}.{slug}.mp4"
                shutil.move(str(cam.path), video)
                # the same entries as encode_archive.py; the raw images would have been contiguous uint8 datasets
                entry = index.create_group(slug)
                entry.attrs["topic"] = topic
                entry.attrs["video"] = video.name
                entry.attrs["frame_shape"] = cam.shape
                entry.attrs["dtype"] = "uint8"
                entry.attrs["nominal_fps"] = fps
                entry.attrs["compression"] = ""
                entry.attrs["compression_opts"] = -1
                entry.attrs["shuffle"] = False
                entry.attrs["chunks"] = np.array([0], dtype=np.int64)
                entry.create_group("group_attrs")   # the converter sets no attributes on image groups
                entry.create_dataset("timestamps", data=ts)
                info = {"topic": topic, "frames": len(ts), "shape": list(cam.shape), "nominal_fps": fps,
                        "video_bytes": video.stat().st_size, "frames_dropped": cam.dropped}
                info.update(_check(ffmpeg, video, cam, threads))
                if info["frames_decoded"] != len(ts):
                    summary["errors"].append(f"{slug}: {info['frames_decoded']} frames decoded, {len(ts)} recorded")
                if info["psnr_min"] < min_psnr:
                    summary["errors"].append(f"{slug}: lowest checked frame PSNR {info['psnr_min']:.1f} dB < {min_psnr} dB")
                summary["cameras"][slug] = info
        if not summary["cameras"] and not summary["errors"]:
            summary["errors"].append("no camera topic found")
        for f in sorted(work.iterdir()):
            summary["files"][f.name] = {"bytes": f.stat().st_size, "sha256": sha256(f)}
        summary["archive_bytes"] = sum(v["bytes"] for v in summary["files"].values())
        summary["seconds"] = round(time.time() - t0, 1)
        if seconds is not None:
            summary["recording_seconds"] = round(seconds, 1)
        summary["ok"] = not summary["errors"]
        for f in list(work.iterdir()):
            os.replace(f, out_dir / f.name)
        write_json_atomic(out_dir / f"{stem}{PENDING}", summary)
        return summary
    finally:
        shutil.rmtree(work, ignore_errors=True)


def finalize(archive_dir, stem, raw_dir=None):
    """Complete a live archive: copy <raw_dir>/<stem>.meta.json in (when it exists) and write <stem>.archive.json,
    the mark of a complete archive, last. Returns the summary, or None when there was nothing to finalize."""
    archive_dir = Path(archive_dir)
    pending = archive_dir / f"{stem}{PENDING}"
    try:
        summary = json.loads(pending.read_text())
    except (OSError, ValueError):
        return None
    meta = Path(raw_dir) / f"{stem}.meta.json" if raw_dir else None
    if meta is not None and meta.is_file():
        target = archive_dir / meta.name
        shutil.copy2(meta, target)
        summary["files"][meta.name] = {"bytes": target.stat().st_size, "sha256": sha256(target)}
        summary["archive_bytes"] = sum(v["bytes"] for v in summary["files"].values())
    write_json_atomic(archive_dir / f"{stem}{FINAL}", summary)
    pending.unlink(missing_ok=True)
    return summary


def pending_stems(archive_dir, older_than=None):
    """Stems with a live archive still waiting for finalize(); with older_than (s), only those that waited longer."""
    archive_dir = Path(archive_dir)
    if not archive_dir.is_dir():
        return []
    now = time.time()
    return sorted(f.name[: -len(PENDING)] for f in archive_dir.glob(f"*{PENDING}")
                  if older_than is None or now - f.stat().st_mtime > older_than)


def live_stems(archive_dir):
    """Stems of complete live archives (.archive.json with "live": true) in one session's archive folder."""
    out = []
    for f in sorted(Path(archive_dir).glob(f"*{FINAL}")) if Path(archive_dir).is_dir() else []:
        try:
            if json.loads(f.read_text()).get("live"):
                out.append(f.name[: -len(FINAL)])
        except (OSError, ValueError):
            pass
    return out
