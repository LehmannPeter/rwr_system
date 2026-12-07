"""Demo day mode (added 2026-12-06): graded runs of Task 2 as the course runs them since the rules update of 2026-12-06.

Rules this follows: each subtask is six 30 s runs, the grade is the median number of relocations. Before each run the TA
places the cube at a random position; the team then starts the policy (about 10 s of preparation) and the TA starts the
30 s clock. Nobody may touch the cube or the robot during a run. Subtask 2.2 may use the colour switch (red-only policy
for a red cube, the all-colour policy otherwise): that counts as one policy.

What this module keeps (no ROS here; server.py drives it):
  - settings: the failed-grasp check for the launch (since 2026-12-07; off by default: after that many failed grasps
    in a row the inference node moves the arm back to the center pose and the policy continues), the subtask on show, the policy for each subtask (chosen on demo day, not fixed in code), the start pose
    for each subtask (center or the red drop pose), the controller (multipanda or the ROS 1 impedance controller), the
    margin after the TA's 30 s before the policy is stopped, and a longest run for when the TA clock is not marked.
  - runs: per subtask, one entry per run: the evaluated run's id, what the colour switch saw, which policy ran, when
    the TA clock was marked, the live count's placements, the count inside the TA's 30 s, and the official count the
    team types in from the TA. The median uses the official count where there is one, else the live count.
Removed runs and earlier series are kept under "archived", never deleted.

Checks never block a run here: the page shows them and the team decides (person's decision, 2026-12-06)."""
import json
import statistics
import threading
import time
from pathlib import Path

SUBTASKS = {"2.1": "Single colour", "2.2": "Random colours", "2.3": "Bonus: several cubes, target command"}
RUNS_PER_SUBTASK = 6
TA_SECONDS = 30.0
CONTROLLERS = {"multipanda": "multipanda (MPC, ROS 2)", "impedance": "ROS 1 impedance controller"}
START_POSES = {"center": "Center pose", "drop_red": "Red drop pose"}
DEFAULT_MARGIN_S = 3.0     # the policy stops this long after the TA's 30 s (their clock starts by hand, a little late)
DEFAULT_MAX_RUN_S = 45.0   # without a TA clock mark: about 10 s of preparation, 30 s, a margin
GRASP_RESET_CHOICES = (0, 2, 3, 4, 5, 6)   # failed-grasp check of the launch: failed grasps in a row before the arm goes back; 0 = off


class DemoError(Exception):
    pass


def _preset():
    return {"run": "", "ckpt": "", "red_run": "", "red_ckpt": "", "blue_run": "", "blue_ckpt": "",
            "yellow_run": "", "yellow_ckpt": "", "start_pose": "center"}


def _num(value, lo, hi, what):
    try:
        v = float(value)
    except (TypeError, ValueError):
        raise DemoError(f"{what}: enter a number.")
    if not lo <= v <= hi:
        raise DemoError(f"{what}: between {lo:g} and {hi:g}.")
    return v


class DemoDay:
    def __init__(self, path, clock=time.time):
        self.path = Path(path)
        self.clock = clock
        self._lock = threading.Lock()
        self.on = False
        self.subtask = "2.2"
        self.controller = "multipanda"
        self.margin_s = DEFAULT_MARGIN_S
        self.max_run_s = DEFAULT_MAX_RUN_S
        self.grasp_reset = 0
        self.presets = {s: _preset() for s in SUBTASKS}
        self.runs = {s: [] for s in SUBTASKS}
        self.archived = []
        self.current = None        # the run that is going on: (subtask, entry)
        self.message = ""
        self._load()

    # -- storage -------------------------------------------------------------------------------------------------
    def _load(self):
        try:
            data = json.loads(self.path.read_text())
        except (OSError, ValueError):
            return
        self.on = bool(data.get("on", False))
        self.subtask = data.get("subtask") if data.get("subtask") in SUBTASKS else "2.2"
        self.controller = data.get("controller") if data.get("controller") in CONTROLLERS else "multipanda"
        try:
            self.margin_s = _num(data.get("margin_s", DEFAULT_MARGIN_S), 0, 30, "margin")
            self.max_run_s = _num(data.get("max_run_s", DEFAULT_MAX_RUN_S), 10, 600, "longest run")
        except DemoError:
            pass
        self.grasp_reset = data.get("grasp_reset") if data.get("grasp_reset") in GRASP_RESET_CHOICES else 0
        for s in SUBTASKS:
            p = (data.get("presets") or {}).get(s) or {}
            self.presets[s] = {**_preset(), **{k: str(v) for k, v in p.items() if k in _preset()}}
            if self.presets[s]["start_pose"] not in START_POSES:
                self.presets[s]["start_pose"] = "center"
            self.runs[s] = [r for r in (data.get("runs") or {}).get(s) or [] if isinstance(r, dict)]
        self.archived = [r for r in data.get("archived") or [] if isinstance(r, dict)]
        for s, runs in self.runs.items():   # a run that was going on when APE stopped: ended unknown
            for r in runs:
                if r.get("ended_s") is None:
                    r["ended_s"], r["end_reason"] = r.get("ended_s"), r.get("end_reason") or "APE restarted during the run"

    def _save(self):
        data = {"on": self.on, "subtask": self.subtask, "controller": self.controller, "margin_s": self.margin_s,
                "max_run_s": self.max_run_s, "grasp_reset": self.grasp_reset, "presets": self.presets, "runs": self.runs, "archived": self.archived}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=1))
        tmp.replace(self.path)

    # -- settings ------------------------------------------------------------------------------------------------
    def set(self, body):
        """Change settings from the page: on, subtask, controller, margin_s, max_run_s, grasp_reset, preset {subtask, run, ckpt,
        red_run, red_ckpt, blue_run, blue_ckpt, yellow_run, yellow_ckpt, start_pose}. Not during a run (except on/off of nothing)."""
        with self._lock:
            if self.current and any(k in body for k in ("subtask", "controller", "preset")):
                raise DemoError("A run is going on. Stop it first.")
            if "on" in body:
                self.on = bool(body["on"])
            if "subtask" in body:
                if body["subtask"] not in SUBTASKS:
                    raise DemoError("Unknown subtask.")
                self.subtask = body["subtask"]
            if "controller" in body:
                if body["controller"] not in CONTROLLERS:
                    raise DemoError("Unknown controller.")
                self.controller = body["controller"]
            if "margin_s" in body:
                self.margin_s = _num(body["margin_s"], 0, 30, "Margin after the 30 s")
            if "max_run_s" in body:
                self.max_run_s = _num(body["max_run_s"], 10, 600, "Longest run")
            if "grasp_reset" in body:
                try:
                    v = int(body["grasp_reset"] or 0)
                except (TypeError, ValueError):
                    v = None
                if v not in GRASP_RESET_CHOICES:
                    raise DemoError("Failed-grasp check: off, or 2 to 6 failed grasps in a row.")
                self.grasp_reset = v
            p = body.get("preset")
            if isinstance(p, dict):
                s = p.get("subtask", self.subtask)
                if s not in SUBTASKS:
                    raise DemoError("Unknown subtask.")
                if "start_pose" in p and p["start_pose"] not in START_POSES:
                    raise DemoError("Unknown start pose.")
                self.presets[s].update({k: str(v or "") for k, v in p.items() if k in _preset()})
                if s != "2.2":   # the colour switch is for subtask 2.2 only
                    for c in ("red", "blue", "yellow"):
                        self.presets[s][f"{c}_run"] = self.presets[s][f"{c}_ckpt"] = ""
            self._save()

    def preset(self, subtask=None):
        return dict(self.presets[subtask or self.subtask])

    # -- runs ----------------------------------------------------------------------------------------------------
    def begin(self, trial_id, t0, run, ckpt, switch=None):
        """A run of the subtask on show has started (the policy was started from the Demo day card)."""
        with self._lock:
            if self.current:
                raise DemoError("A run is already going on.")
            s = self.subtask
            entry = {"n": len(self.runs[s]) + 1, "trial": trial_id or "", "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
                     "t0": round(t0, 3), "run": run, "ckpt": ckpt, "controller": self.controller,
                     "start_pose": self.presets[s]["start_pose"],
                     "colour": (switch or {}).get("colour") if switch else None,
                     "switch_policy": (switch or {}).get("policy") if switch else None,
                     "ta_at_s": None, "ended_s": None, "end_reason": "", "placed_s": [], "official": None, "note": ""}
            self.runs[s].append(entry)
            self.current = (s, entry)
            self.message = ""
            self._save()
            return entry

    def meta(self):
        """What goes into the evaluated run's trial.json: which subtask and which run of it."""
        s = self.subtask
        return {"subtask": s, "run_number": len(self.runs[s]) + 1, "controller": self.controller,
                "start_pose": self.presets[s]["start_pose"]}

    def ta_clock(self, now=None):
        """The TA has started the 30 s clock (marked by a click; pressing again moves the mark)."""
        now = self.clock() if now is None else now
        with self._lock:
            if not self.current:
                raise DemoError("No run is going on.")
            entry = self.current[1]
            entry["ta_at_s"] = round(max(0.0, now - entry["t0"]), 2)
            self._save()
            return entry["ta_at_s"]

    def stop_due(self, now=None):
        """Why the policy of the current run should stop now ("" = not yet)."""
        now = self.clock() if now is None else now
        with self._lock:
            if not self.current:
                return ""
            e = self.current[1]
            t = now - e["t0"]
            if e["ta_at_s"] is not None and t >= e["ta_at_s"] + TA_SECONDS + self.margin_s:
                return f"{TA_SECONDS:.0f} s after the TA clock (+{self.margin_s:g} s)"
            if e["ta_at_s"] is None and t >= self.max_run_s:
                return f"longest run ({self.max_run_s:g} s) without a TA clock mark"
            return ""

    def finish(self, placed_s, reason, now=None):
        """The policy of the current run has stopped. placed_s: the live count's placement times (s after the start)."""
        now = self.clock() if now is None else now
        with self._lock:
            if not self.current:
                return None
            e = self.current[1]
            e["ended_s"] = round(max(0.0, now - e["t0"]), 2)
            e["end_reason"] = reason or e["end_reason"] or "stopped"
            e["placed_s"] = [round(float(t), 1) for t in (placed_s or []) if t is not None]
            self.current = None
            self._save()
            return e

    @staticmethod
    def window(e):
        """The TA's 30 s in run time: from the clock mark, or from the start if it was not marked."""
        a = e["ta_at_s"] if e.get("ta_at_s") is not None else 0.0
        return a, a + TA_SECONDS

    @classmethod
    def counted(cls, e, placed_s=None):
        a, b = cls.window(e)
        return sum(1 for t in (e.get("placed_s") if placed_s is None else placed_s) or [] if a <= t <= b)

    @classmethod
    def score(cls, e):
        return e["official"] if e.get("official") is not None else cls.counted(e)

    def _find(self, subtask, n):
        for e in self.runs.get(subtask, []):
            if e["n"] == n:
                return e
        raise DemoError(f"Run {n} of {subtask} not found.")

    def edit(self, subtask, n, body):
        """After a run: the official count (from the TA; empty = use the live count) and a note."""
        with self._lock:
            e = self._find(subtask, int(n))
            if "official" in body:
                v = body["official"]
                if v in (None, ""):
                    e["official"] = None
                else:
                    try:
                        e["official"] = int(v)
                    except (TypeError, ValueError):
                        raise DemoError("The official count is a whole number.")
                    if not 0 <= e["official"] <= 30:
                        raise DemoError("The official count must be between 0 and 30.")
            if "note" in body:
                e["note"] = str(body["note"] or "")[:300]
            self._save()
            return e

    def remove(self, subtask, n):
        """Take a run out of the series (kept under archived), e.g. a false start. Numbers of later runs move up."""
        with self._lock:
            e = self._find(subtask, int(n))
            if self.current and self.current[1] is e:
                raise DemoError("This run is going on. Stop it first.")
            self.runs[subtask].remove(e)
            self.archived.append({**e, "subtask": subtask, "removed": time.strftime("%Y-%m-%d %H:%M:%S")})
            for i, r in enumerate(self.runs[subtask], 1):
                r["n"] = i
            self._save()

    def new_series(self, subtask):
        """Start the six runs of a subtask again (a rehearsal before the real ones); the old runs go to archived."""
        with self._lock:
            if self.current and self.current[0] == subtask:
                raise DemoError("A run is going on. Stop it first.")
            stamp = time.strftime("%Y-%m-%d %H:%M:%S")
            self.archived += [{**e, "subtask": subtask, "removed": stamp, "series_ended": True} for e in self.runs[subtask]]
            self.runs[subtask] = []
            self._save()

    def median(self, subtask):
        scores = [self.score(e) for e in self.runs[subtask] if e.get("ended_s") is not None]
        return statistics.median(scores) if scores else None

    # -- for the page ------------------------------------------------------------------------------------------------
    def info(self, live_placed=None, now=None):
        """Everything the card shows. live_placed: the live count's placement times of the run going on."""
        now = self.clock() if now is None else now
        with self._lock:
            cur = None
            if self.current:
                s, e = self.current
                t = now - e["t0"]
                ta = e["ta_at_s"]
                cur = {"subtask": s, "n": e["n"], "elapsed_s": round(t, 1), "ta_at_s": ta, "colour": e["colour"], "run": e["run"],
                       "ta_left_s": round(ta + TA_SECONDS - t, 1) if ta is not None else None,
                       "counted": self.counted(e, live_placed or []), "placed_s": list(live_placed or [])}
            runs = {s: [{**e, "counted": self.counted(e), "score": self.score(e), "window": self.window(e)} for e in rs]
                    for s, rs in self.runs.items()}
            return {"on": self.on, "subtask": self.subtask, "subtasks": SUBTASKS, "controller": self.controller,
                    "controllers": CONTROLLERS, "start_poses": START_POSES, "margin_s": self.margin_s, "max_run_s": self.max_run_s,
                    "grasp_reset": self.grasp_reset, "grasp_reset_choices": GRASP_RESET_CHOICES,
                    "runs_per_subtask": RUNS_PER_SUBTASK, "ta_seconds": TA_SECONDS, "presets": self.presets, "runs": runs,
                    "medians": {s: self.median(s) for s in SUBTASKS}, "current": cur, "message": self.message,
                    "archived": len(self.archived)}
