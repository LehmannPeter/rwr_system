"""A Clear that checks a demo before it is encoded must not keep APE's automatic copy from sending it later
(s17_2026-11-28 0003: Clear ran while the demo waited to be encoded, its "no complete archive" check made the
automatic copy skip it, and it was never copied). Runs without ROS, ffmpeg or a server: fake archives, a local folder
as the Training machine, archive_job.py itself and Background._to_copy with a minimal station.
Usage: python tests/test_copy_after_clear.py [work dir]   (APE_RSYNC = an rsync >= 3.2.3 if the system one is older)
Prints one line per check; "FAIL" marks a check that did not hold; exit code 1 if any failed."""
import json, os, shutil, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import archive_job  # noqa: E402
import background  # noqa: E402
import station_data  # noqa: E402

SES = "s99_2026-11-28_test"
results = []


def check(name, ok, extra=""):
    results.append(bool(ok))
    print(("ok   " if ok else "FAIL ") + name + (f"  ({extra})" if extra else ""), flush=True)


def fake_raw(data, stem):
    raw = data / "raw" / SES
    raw.mkdir(parents=True, exist_ok=True)
    (raw / f"{stem}.h5").write_bytes(os.urandom(4096))


def fake_archive(data, stem, status):
    """What encode_archive.py leaves for one demo (its files and <demo>.archive.json listing them), and the archive
    part of its status that the encoder's caller writes (record_archive)."""
    arc = data / "archive" / SES
    arc.mkdir(parents=True, exist_ok=True)
    files = {}
    for name in (f"{stem}.h5", f"{stem}.oakd_front_view.mp4"):
        (arc / name).write_bytes(os.urandom(2048))
        files[name] = {"bytes": 2048}
    (arc / f"{stem}.archive.json").write_text(json.dumps({
        "ok": True, "errors": [], "files": files, "archive_bytes": 4096,
        "source_bytes": (data / "raw" / SES / f"{stem}.h5").stat().st_size}))
    archive_job.record_archive(status / SES, arc, data / "raw" / SES, stem)


def job(data, status, dest, action, *extra):
    argv = [action, "--data", str(data), "--session", SES, "--status-dir", str(status), "--local-dest", str(dest),
            "--no-processed", "--no-require-hf-backup", "--rsync", os.environ.get("APE_RSYNC", "rsync"), *extra]
    archive_job.main(argv)


class Station:
    """The parts of APE's station that Background._to_copy uses."""
    def __init__(self, data, status):
        self.data, self.raw, self.archive_status = data, data / "raw", status

    def copy_enabled(self):
        return True

    def discarded(self):
        return set()


def verdict(status, stem):
    return json.loads((status / SES / f"{stem}.json").read_text()).get("verified") or {}


def main():
    work = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(tempfile.mkdtemp(prefix="ape_copy_after_clear_"))
    data, status, dest = work / "data", work / "status", work / "training_machine"
    for d in (data, status, dest):
        shutil.rmtree(d, ignore_errors=True)
    bg = background.Background(Station(data, status), lambda: "", lambda: False, lambda s: None, work / "bg.log")
    to_copy = lambda: bg._to_copy(bg._raw_files(), set())

    # A: saved, encoded and copied by the automatic copy. B: saved, not encoded yet when Clear runs.
    fake_raw(data, "A"); fake_archive(data, "A", status)
    job(data, status, dest, "transfer", "--no-encode", "--demo", "A")
    check("A copied by a --demo transfer is verified and marked copied", verdict(status, "A").get("ok") and verdict(status, "A").get("copied") is True)
    fake_raw(data, "B")
    job(data, status, dest, "clear")
    v = verdict(status, "B")
    check("Clear before B is encoded: B not verified, not marked copied", not v.get("ok") and v.get("copied") is False, v.get("problems"))
    fake_archive(data, "B", status)
    check("B encoded after that Clear: the automatic copy takes it", to_copy() == (SES, ["B"]), to_copy())
    shown = station_data.Station.archive_state(type("S", (), {"archive_status": status})(), SES, "B")
    check("APE lists B as archived, not copied yet (not as not verified)", shown and shown["state"] == "archived", shown)

    # A Clear between the encode and the copy (the s17 0003 state at 22:20) does not block it either.
    job(data, status, dest, "clear")
    v = verdict(status, "B")
    check("Clear after B is encoded but before it is copied: still not marked copied", v.get("copied") is False, v.get("problems"))
    check("... and the automatic copy still takes it", to_copy() == (SES, ["B"]), to_copy())

    job(data, status, dest, "transfer", "--no-encode", "--demo", "B")
    v = verdict(status, "B")
    check("B copied by the automatic copy's job: verified and marked copied", v.get("ok") and v.get("copied") is True, v)
    check("nothing left to copy", to_copy() is None, to_copy())

    # C: sent, but different on the Training machine: left to Transfer new demos, also after a later Clear.
    fake_raw(data, "C"); fake_archive(data, "C", status)
    job(data, status, dest, "transfer", "--no-encode", "--demo", "C")
    (dest / "archive" / SES / "C.oakd_front_view.mp4").write_bytes(os.urandom(2048))
    job(data, status, dest, "clear")
    v = verdict(status, "C")
    check("C differs on the Training machine: not verified, still marked copied after a Clear", not v.get("ok") and v.get("copied") is True, v.get("problems"))
    check("... and the automatic copy leaves it alone", to_copy() is None, to_copy())

    # A check written before verified.copied existed counts as sent (unchanged behaviour for old demos).
    fake_raw(data, "D"); fake_archive(data, "D", status)
    archive_job.save_status(status / SES, "D", archive={"ok": True},
                            verified={"ok": False, "at": "2026-11-27 10:00:00", "problems": ["x"], "files": {}})
    check("old check without copied: the automatic copy leaves it alone", to_copy() is None, to_copy())
    job(data, status, dest, "clear")
    check("... and a Clear keeps it counted as sent", verdict(status, "D").get("copied") is True, verdict(status, "D"))

    print(f"{sum(results)} of {len(results)} checks ok", flush=True)
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
