"""Station check: is the station set up as it was when the training data was recorded? No ROS here.

The reference is station_standard/ (built 2026-11-30 from the demos' .meta.json, the processed files and the
evaluated runs of 29 Nov; see standard.json "about"). Items, each with a level:

  confirm  the retargeter settings, the retargeter's hand-model adjustments, the hand config and the hand
           calibration differ from the files every demo of s02-s20 was recorded with. Recording and live policy
           starts are refused until someone confirms the change in the page; a confirmation is tied to that exact
           file content (sha256) and logged in data/station_check_log.csv, so a further change asks again.
           "Adopt as new reference" (note required) makes the changed file the reference from then on: the
           adopted text is kept in data/station_reference/ with the reference it replaced, as a history; the
           files in station_standard/ are never changed.
  warn     camera identity (factory intrinsics, which differ per device and give away a swapped or replaced camera),
           image size and frame rate; the Franka controller's parameters (against the 29 Nov evaluations); local
           changes in the rwr_system checkout. Shown until they go away; nothing is refused.

The side camera position (camera_shift.py) is a warn item too; server.py adds it.
"""
import csv
import difflib
import hashlib
import json
import threading
import time
from pathlib import Path

STANDARD_DIR = Path(__file__).resolve().parent / "station_standard"


def sha256_text(text):
    return hashlib.sha256(text.encode()).hexdigest()


def short_diff(old, new, limit=8):
    """The changed lines of a file, at most `limit`, as '-old' / '+new'."""
    out = [line for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0)
           if line[:1] in "+-" and not line.startswith(("+++", "---"))]
    return out[:limit] + ([f"... {len(out) - limit} more changed lines"] if len(out) > limit else [])


def log_row(log_path, action, key, label, reference_sha, new_sha, note):
    """One row of data/station_check_log.csv: every confirmation and every adopted reference."""
    log_path = Path(log_path)
    new = not log_path.exists()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "action", "key", "what", "reference_sha256", "new_sha256", "note"])
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S"), action, key, label, reference_sha[:16], new_sha[:16], note])


class References:
    """References adopted at the station, on top of station_standard/: per file key a history
    [{sha256, file, adopted_at, note, replaces_sha256}] in <folder>/references.json, each adopted text kept as its own
    file. The last entry is the reference in force; without one it is the file in station_standard/."""

    def __init__(self, folder):
        self.folder = Path(folder)
        self._lock = threading.Lock()

    def _load(self):
        try:
            return json.loads((self.folder / "references.json").read_text())
        except Exception:
            return {}

    def history(self, key):
        return list(self._load().get(key, []))

    def active(self, key):
        """(entry, text) of the adopted reference in force for this key, or None."""
        h = self.history(key)
        if not h:
            return None
        try:
            text = (self.folder / h[-1]["file"]).read_text()
        except Exception:
            return None
        return (h[-1], text) if sha256_text(text) == h[-1]["sha256"] else None   # a damaged copy never counts

    def adopt(self, key, text, replaces_sha, note):
        with self._lock:
            data = self._load()
            sha = sha256_text(text)
            name = f"{key}/{time.strftime('%Y%m%d-%H%M%S')}_{sha[:12]}.txt"
            (self.folder / key).mkdir(parents=True, exist_ok=True)
            (self.folder / name).write_text(text)
            entry = {"sha256": sha, "file": name, "adopted_at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note, "replaces_sha256": replaces_sha}
            data.setdefault(key, []).append(entry)
            tmp = self.folder / "references.json.tmp"
            tmp.write_text(json.dumps(data, indent=1))
            tmp.replace(self.folder / "references.json")
        return entry


class Confirmations:
    """Which differing file contents a person has confirmed: {key: {sha256, at, note}} in a JSON file, every
    confirmation also as a row of a CSV log."""

    def __init__(self, path, log_path):
        self.path, self.log_path = Path(path), Path(log_path)
        self._lock = threading.Lock()

    def _load(self):
        try:
            return json.loads(self.path.read_text())
        except Exception:
            return {}

    def confirmed(self, key, sha):
        entry = self._load().get(key)
        return entry if entry and entry.get("sha256") == sha else None

    def confirm(self, key, sha, standard_sha, note, label):
        with self._lock:
            data = self._load()
            data[key] = {"sha256": sha, "at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": note}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps(data, indent=1))
            tmp.replace(self.path)
        log_row(self.log_path, "confirm", key, label, standard_sha, sha, note)
        return data[key]


class StationCheck:
    def __init__(self, live_paths, confirmations, standard_dir=STANDARD_DIR, clock=time.time, references=None):
        """live_paths: {key: Path} of the files the station uses now, for the keys of standard.json "files".
        references: References adopted at the station (None: only station_standard/ counts)."""
        self.dir = Path(standard_dir)
        self.std = json.loads((self.dir / "standard.json").read_text())
        self.live_paths = {k: Path(v) for k, v in live_paths.items()}
        self.conf = confirmations
        self.refs = references
        self.clock = clock
        self.intrinsics = {}       # cam -> (time, {fx, fy, cx, cy})
        self.rates = {}            # cam -> [(time, hz)]
        self.sizes = {}            # cam -> (time, width, height)
        self.controller = None     # (time, snapshot) of the Franka controller's parameters
        self.code = None           # (time, {repo: [changed files]})

    # -- files (confirm) ---------------------------------------------------------------------------------------
    def reference(self, key):
        """(sha256, text, where it comes from) of the reference in force for a file key."""
        ref = self.std["files"][key]
        adopted = self.refs.active(key) if self.refs else None
        if adopted:
            return adopted[0]["sha256"], adopted[1], f"the reference adopted {adopted[0]['adopted_at']} ({adopted[0]['note']})"
        return ref["sha256"], (self.dir / ref["file"]).read_text(), f"the version every demo of {ref['same_in']} was recorded with"

    def files(self):
        """Per file: {key, label, state: same | differs | missing, sha256, standard_sha256 (the reference in force),
        reference (words), original (True while the reference is the one of station_standard/), diff, confirmed}."""
        out = []
        for key, ref in self.std["files"].items():
            path = self.live_paths.get(key)
            ref_sha, ref_text, ref_words = self.reference(key)
            r = {"key": key, "label": ref["label"], "path": str(path) if path else None, "standard_sha256": ref_sha,
                 "reference": ref_words, "original": ref_sha == ref["sha256"]}
            try:
                text = path.read_text()
            except Exception:
                out.append({**r, "state": "missing", "sha256": None, "diff": [], "confirmed": None})
                continue
            sha = sha256_text(text)
            if sha == ref_sha:
                out.append({**r, "state": "same", "sha256": sha, "diff": [], "confirmed": None})
                continue
            out.append({**r, "state": "differs", "sha256": sha, "diff": short_diff(ref_text, text), "confirmed": self.conf.confirmed(key, sha)})
        return out

    def confirm(self, key, note=""):
        f = next((x for x in self.files() if x["key"] == key), None)
        if f is None or f["state"] != "differs":
            raise ValueError("Nothing to confirm: that file is as recorded, or unknown.")
        return self.conf.confirm(key, f["sha256"], f["standard_sha256"], str(note or "")[:200], f["label"])

    def adopt(self, key, note):
        """Make the file as it is now the reference for this key. The note is required; the reference it replaces
        stays in the history."""
        note = " ".join(str(note or "").split())[:200]
        if not note:
            raise ValueError("Write a note first: why this becomes the new reference.")
        if self.refs is None:
            raise ValueError("No folder for adopted references is set.")
        f = next((x for x in self.files() if x["key"] == key), None)
        if f is None or f["state"] != "differs":
            raise ValueError("Nothing to adopt: that file is the reference already, or unknown.")
        text = self.live_paths[key].read_text()
        entry = self.refs.adopt(key, text, f["standard_sha256"], note)
        log_row(self.conf.log_path, "adopt", key, f["label"], f["standard_sha256"], entry["sha256"], note)
        return entry

    # -- cameras (warn) ----------------------------------------------------------------------------------------
    def feed_intrinsics(self, cam, fx, fy, cx, cy):
        self.intrinsics[cam] = (self.clock(), {"fx": float(fx), "fy": float(fy), "cx": float(cx), "cy": float(cy)})

    def feed_frame(self, cam, width, height):
        self.sizes[cam] = (self.clock(), int(width), int(height))

    def feed_rate(self, cam, hz):
        now = self.clock()
        window = float(self.std["camera_rules"]["rate_window_s"])
        self.rates.setdefault(cam, []).append((now, float(hz)))
        self.rates[cam] = [x for x in self.rates[cam] if x[0] > now - window]

    def cameras(self):
        """Per camera: {cam, problems: [...], intrinsics, size, hz}. Only what was seen in the last few seconds counts."""
        now, rules, out = self.clock(), self.std["camera_rules"], []
        for cam, ref in self.std["cameras"].items():
            problems, r = [], {"cam": cam}
            it = self.intrinsics.get(cam)
            if it and now - it[0] < 10.0:
                k = it[1]
                r["intrinsics"] = {n: round(v, 2) for n, v in k.items()}
                off = max(abs(k[n] - ref[n]) for n in ("fx", "fy", "cx", "cy"))
                if off > rules["intrinsics_tol_px"]:
                    other = [c for c, o in self.std["cameras"].items() if c != cam and max(abs(k[n] - o[n]) for n in ("fx", "fy", "cx", "cy")) <= rules["intrinsics_tol_px"]]
                    problems.append(f"its factory intrinsics (fx {k['fx']:.1f}, cx {k['cx']:.1f}, cy {k['cy']:.1f}) "
                                    + (f"are those of the {other[0].replace('oakd_', '').replace('_', ' ')} camera: the two cameras are swapped" if other
                                       else f"belong to another device than in every recording (fx {ref['fx']:.1f}, cx {ref['cx']:.1f}, cy {ref['cy']:.1f})"))
            sz = self.sizes.get(cam)
            if sz and now - sz[0] < 10.0:
                r["size"] = [sz[1], sz[2]]
                if (sz[1], sz[2]) != (ref["width"], ref["height"]):
                    problems.append(f"its images are {sz[1]}x{sz[2]}, the recordings {ref['width']}x{ref['height']}")
            rs = [hz for t, hz in self.rates.get(cam, []) if now - t < rules["rate_window_s"]]
            if len(rs) >= 5:
                hz = sorted(rs)[len(rs) // 2]
                r["hz"] = hz
                if hz < rules["min_hz"]:
                    problems.append(f"it delivers {hz:.0f} images per second over the last {rules['rate_window_s']:.0f} s, the recordings {ref['hz']:.0f}")
            r["problems"] = problems
            out.append(r)
        return out

    # -- Franka controller parameters (warn) -------------------------------------------------------------------
    def feed_controller(self, snapshot):
        if snapshot and snapshot.get("nodes"):
            self.controller = (self.clock(), snapshot)

    def controller_differences(self):
        """[(node, parameter, what)] against the 29 Nov evaluations, or None when no snapshot was read yet."""
        if not self.controller:
            return None
        ref, now = self.std["controller"]["params"], self.controller[1]["nodes"]
        out = []
        for node, params in ref.items():
            if node not in now:
                out.append((node, "", "node missing"))
                continue
            for k, e in params.items():
                if k not in now[node]:
                    out.append((node, k, "missing"))
                elif hashlib.sha256(json.dumps(now[node][k], sort_keys=True).encode()).hexdigest()[:16] != e["sha256"]:
                    out.append((node, k, f"{e['value']} -> {now[node][k]}" if "value" in e else "changed"))
        for node, params in now.items():
            for k in params:
                if k not in ref.get(node, {}) and node in ref:
                    out.append((node, k, "new"))
        return out

    # -- code state (warn) -------------------------------------------------------------------------------------
    def feed_code(self, changes):
        """changes: {repo name: [tracked files with local changes]}."""
        self.code = (self.clock(), changes)

    # -- everything --------------------------------------------------------------------------------------------
    def items(self):
        """[{key, level: confirm | confirmed | warn, title, detail, ...}] for the box at the top of the page."""
        items = []
        for f in self.files():
            if f["state"] == "differs":
                base = {"key": f"file:{f['key']}", "file": f["key"], "path": f["path"], "diff": f["diff"]}
                text = f"{f['path']} differs from {f['reference']}."
                if f["confirmed"]:
                    c = f["confirmed"]
                    items.append({**base, "level": "confirmed", "title": f"{f['label']}: changed, confirmed {c['at']}",
                                  "detail": text + " Confirmed as intended; demos and policy runs use the changed file, and their "
                                  ".meta.json / trial.json say so." + (f" Note: {c['note']}" if c.get("note") else "")})
                else:
                    items.append({**base, "level": "confirm", "title": f"{f['label']} changed",
                                  "detail": text + " If the change is intended (e.g. a new calibration), confirm it; otherwise put the file back."})
            elif f["state"] == "missing" and f["path"]:
                items.append({"key": f"file:{f['key']}", "level": "warn", "title": f"{f['label']}: cannot be checked",
                              "detail": f"{f['path']} cannot be read."})
        for c in self.cameras():
            if c["problems"]:
                name = c["cam"].replace("oakd_", "").replace("_view", "")
                items.append({"key": f"camera:{c['cam']}", "level": "warn", "title": f"{name.capitalize()} camera differs",
                              "detail": "; ".join(c["problems"]) + "."})
        diff = self.controller_differences()
        if diff:
            shown = ", ".join(f"{n.split('/')[-1]} {k} ({w})".replace(" ()", "") for n, k, w in diff[:6])
            items.append({"key": "controller", "level": "warn", "title": "Franka controller parameters differ",
                          "detail": f"Against the evaluated runs of 29 Nov: {shown}" + (f" and {len(diff) - 6} more" if len(diff) > 6 else "")
                          + f" (read {time.strftime('%H:%M', time.localtime(self.controller[0]))})."})
        if self.code and any(self.code[1].values()):
            txt = "; ".join(f"{repo}: {', '.join(fs[:5])}{' …' if len(fs) > 5 else ''}" for repo, fs in self.code[1].items() if fs)
            items.append({"key": "code", "level": "warn", "title": "Code with local changes",
                          "detail": f"Uncommitted changes to tracked files ({txt}). Demos record the commit only, not these changes."})
        return items

    def blocking(self):
        return [i for i in self.items() if i["level"] == "confirm"]

    def meta(self):
        """For a demo's .meta.json or a run's trial.json: what differed, and what was confirmed."""
        files = {f["key"]: {"state": f["state"], "sha256": (f["sha256"] or "")[:16],
                            **({} if f["original"] else {"reference_sha256": f["standard_sha256"][:16], "reference": f["reference"]}),
                            **({"confirmed_at": f["confirmed"]["at"]} if f["confirmed"] else {})} for f in self.files()}
        return {"files": files, "cameras": self.cameras(),
                "controller_differences": [list(d) for d in (self.controller_differences() or [])] if self.controller else None,
                "controller_read_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(self.controller[0])) if self.controller else None,
                "code_changes": self.code[1] if self.code else None,
                "items": [{"key": i["key"], "level": i["level"], "title": i["title"]} for i in self.items()]}
