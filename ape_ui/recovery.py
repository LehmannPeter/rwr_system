"""Teleop recovery mode: the operator takes over from a running policy, and the take-over is recorded as a demo.

The policy launch is started with recovery_dataset:=<session> (run_policy_inference.launch.py), so the Rokoko ingress,
the retargeter (disabled), the arm teleop node (paused) and the logger run next to the policy. Who drives the robot is
explicit here (phase):

  off          no recovery launch
  idle         recovery launch up, nobody drives (policy stopped, teleop paused)
  policy       the policy drives
  taking_over  the take-over sequence runs (a fraction of a second)
  operator     the operator drives and a recovery demo is being recorded (incl. the tail after Stop)
  saving       the demo is being saved (no review: it is saved as it is; Discard in the demo list removes it); the
               restart countdown already runs
  resuming     saved, the countdown still runs (cancel possible)
  aborted      a take-over was refused or broken off: policy stopped, arm holding; the message says why

Take-over: checks first (glove data, logger idle, robot ready, free disk, station check), then stop the policy, wait
until its arm commands have ended (at most STOP_WAIT_S), start the recording, hand follows the glove, optional finger
settle, then arm teleop resumes (from the arm's measured pose, so the arm does not jump). Only the operator's part is
recorded: from the take-over to the Stop press plus the tail (Keep recording after Stop, switched on with the mode).
The restart countdown (station setting resume_s, default RESUME_S, 0 allowed) starts when the logger stops, so it runs
while the demo is saved; the policy starts again when both the save and the countdown are over, and at least WARN_S after
the save, so the page's warning tone always comes WARN_S before the restart; unless cancelled.

Failure label: the demo is saved without one. After the logger's stop the Operate card shows large label buttons; a label
chosen while the demo is still being saved is written as soon as it is saved, one chosen later corrects the last saved
recovery demo (manifest.csv failure column and the .meta.json), until the next take-over.

The evaluated run the take-over interrupted ends with end_reason "takeover"; the recovery demo names it (eval_run), the
policy run/checkpoint and the failure label, in its .meta.json ("recovery") and in manifest.csv (source, policy,
eval_run, failure; rwr_il branch manifest-columns).
"""
import json
import threading
import time

FAILURES = (("missed_grasp", "Missed grasp"), ("dropped_cube", "Dropped cube"), ("wrong_surface", "Wrong surface"),
            ("stuck", "Stuck"), ("cube_pushed_away", "Cube pushed away"), ("two_cubes_grasped", "Two cubes grasped"),
            ("collision", "Collision"), ("other", "Other"))
FAILURE_KEYS = {k for k, _ in FAILURES}
MIN_FREE_GB = 5.0       # no take-over below this: encoding is paused while a policy runs, so raw recordings pile up.
                        # A take-over demo is about 0.5 GB raw (max 0.8, s27 on 2026-12-03) and the node's log has no images
                        # in this mode, so 5 GB is about 10 demos. 20 GB until 2026-12-03 blocked take-overs needlessly.
RESUME_S = 3.0          # default restart countdown, from the logger's stop (setting "resume_s", 0 .. MAX_RESUME_S)
MAX_RESUME_S = 30.0
WARN_S = 1.0            # the restart never comes sooner after the save: the page plays its warning tone WARN_S before
STOP_WAIT_S = 1.5       # longest wait for the policy's arm commands to end (APE sees them stop within 0.5 s)
GLOVE_MAX_AGE_S = 0.5
MAX_SETTLE_S = 2.0


def failure_value(failure):
    """'dropped_cube' / 'dropped_cube;provoked' / '' from {"label", "provoked"} (the manifest's failure column)."""
    label = (failure or {}).get("label") or ""
    return (label + (";provoked" if (failure or {}).get("provoked") else "")) if label else ""


class RecoveryError(Exception):
    pass


class Recovery:
    def __init__(self, S, settings_file, clock=time.time, sleep=time.sleep):
        """S: the server module (monitor, inference, operate, evals, station, policy_command, ...)."""
        self.S, self.settings_file, self.clock, self.sleep = S, settings_file, clock, sleep
        self.session = None
        self.preview = False
        self.phase = "off"
        self.message, self.level = "", ""
        self.takeover = None        # the current or last take-over: times, policy, interrupted run, failure
        self.last_demo = None       # {"session", "file", "eval_run", "failure"} of the last saved recovery demo
        self.resume_at = None       # when the restart countdown ends (set when the logger stops)
        self.restart_cancelled = False
        self.labels = {}
        self.pending_links = []     # (trial id, demo file, give up at): the interrupted run gets the demo's name
        self._lock = threading.Lock()
        self.settle_s, self.resume_s = 0.0, RESUME_S
        self.pending_label = None   # a failure label chosen before the demo is saved: written when it is
        try:
            saved = json.loads(settings_file.read_text()).get("recovery") or {}
            v = float(saved.get("settle_s", 0.0))
            self.settle_s = v if 0.0 <= v <= MAX_SETTLE_S else 0.0
            r = float(saved.get("resume_s", RESUME_S))
            self.resume_s = r if 0.0 <= r <= MAX_RESUME_S else RESUME_S
        except Exception:
            pass

    # -- settings ------------------------------------------------------------------------------------------------
    def _save_settings(self):
        self.S.update_settings(self.settings_file, recovery={"settle_s": self.settle_s, "resume_s": self.resume_s})

    def set_settle(self, value):
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise RecoveryError("Enter the finger settle time in seconds.")
        if not 0.0 <= v <= MAX_SETTLE_S:
            raise RecoveryError(f"The finger settle time must be between 0 and {MAX_SETTLE_S:g} s.")
        self.settle_s = round(v, 2)
        self._save_settings()
        return ""

    def set_resume_s(self, value):
        """Length of the restart countdown, from the logger's stop. 0: the policy starts as soon as the demo is saved."""
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise RecoveryError("Enter the restart countdown in seconds.")
        if not 0.0 <= v <= MAX_RESUME_S:
            raise RecoveryError(f"The restart countdown must be between 0 and {MAX_RESUME_S:g} s.")
        self.resume_s = round(v, 1)
        self._save_settings()
        return ""

    def set_label(self, label, provoked=False):
        """Failure label of the recovery demo just recorded: written into it once it is saved (pending while it is saved),
        or a correction of the last saved one. An empty label removes it."""
        if label and label not in FAILURE_KEYS:
            raise RecoveryError("Unknown failure label.")
        failure = {"label": label or "", "provoked": bool(provoked) and bool(label)}
        with self._lock:
            if self.phase in ("operator", "saving"):
                self.pending_label = failure
                return f"Failure label {failure_value(failure) or 'none'}: written when the demo is saved."
        if not self.last_demo:
            raise RecoveryError("No recovery demo saved in this sitting yet.")
        return self._write_label(failure)

    def _write_label(self, failure):
        d, value = self.last_demo, failure_value(failure)
        stem = d["file"].rsplit(".", 1)[0]
        try:
            self.S.station.set_field(d["session"], stem, "failure", value)
        except Exception as exc:
            raise RecoveryError(f"manifest.csv not changed: {exc}")
        try:
            self.S.station.update_meta(d["session"], stem, ("recovery", "failure"), dict(failure))
        except Exception as exc:
            raise RecoveryError(f"manifest.csv changed, but not the demo's .meta.json: {exc}")
        d["failure"], d["label"] = value, dict(failure)
        return f"Failure of {d['file']} set to {value or 'none'}."

    # -- launch ----------------------------------------------------------------------------------------------------
    def launch_started(self, session, preview):
        with self._lock:
            self.session, self.preview = session, bool(preview)
            self.phase, self.message, self.level = "idle", "", ""
            self.takeover, self.last_demo, self.resume_at, self.pending_links = None, None, None, []
        if not self.S.operate.stop_tail:   # the tail is part of the mode (user decision 2026-11-30)
            self.S.operate.set_stop_tail(True)

    @property
    def active(self):
        return self.session is not None and self.S.inference.running

    def operator_has_control(self):
        return self.active and self.phase in ("taking_over", "operator", "saving")

    # -- take-over -------------------------------------------------------------------------------------------------
    def problems(self):
        """Why a take-over cannot start now ([] = it can)."""
        S, out = self.S, []
        m = S.monitor
        if not self.active:
            return ["Teleop recovery mode is not running: start the policy launch with it ticked (card 4)."]
        if self.preview:
            return ["Take-over is off in preview: the policy does not drive the robot. Start the recovery launch live."]
        if self.phase in ("taking_over", "operator", "saving"):
            return ["The operator has control already."]
        missing = [name for key, name in (("resume", "arm teleop"), ("hand_follow", "retargeter"), ("rec_start", "logger"))
                   if not m.ready(key)]
        if missing:
            out.append(f"{', '.join(missing)} of the recovery launch not up yet")
        glove = (m.stamps.get("glove") or [None])[-1]
        if glove is None or self.clock() - glove > GLOVE_MAX_AGE_S:
            out.append("no glove data (is Rokoko Studio streaming?)")
        robot = m.info().get("robot")
        if not robot or robot.get("mode") != "ready":
            out.append("the robot is not ready")
        if m.moving:
            out.append("the arm is moving to a pose")
        if S.operate.rec != "idle" or S.operate.rec_starting:
            out.append("the last demo is not saved yet")
        free = S.disk_free_gb()
        if free < MIN_FREE_GB:
            out.append(f"only {free:.0f} GB disk space left (at least {MIN_FREE_GB:.0f} GB: raw recordings are not encoded while a policy runs)")
        todo = S.stcheck.blocking()
        if todo:
            out.append("station check: " + ", ".join(i["title"] for i in todo) + " (confirm in the box at the top)")
        return out

    def take_over(self, labels=None):
        S = self.S
        with self._lock:
            problems = self.problems()
            if problems:
                raise RecoveryError("No take-over: " + "; ".join(problems) + ".")
            self.phase, self.resume_at, self.message, self.level = "taking_over", None, "", ""
            self.restart_cancelled, self.pending_label = False, None
        t0 = self.clock()
        tk = {"requested_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)), "run": S.inference.active_policy()[0], "ckpt": S.inference.active_policy()[1],   # with the colour switch: the one that ran
              "eval_run": None, "failure": None, "settle_s": self.settle_s, "policy_was_running": bool(S.inference.policy_on)}
        recording = resumed = False
        try:
            if S.inference.policy_on:
                cur = S.evals.current
                if S.evals.state in ("starting", "running") and cur:
                    tk["eval_run"] = cur["id"]
                    cur["end_reason"] = "takeover"   # evals.finish keeps a reason set before
                S.monitor.policy_command("stop")
            end = t0 + STOP_WAIT_S
            while S.monitor.commands_flowing and self.clock() < end:
                self.sleep(0.02)
            if S.monitor.commands_flowing:
                raise RecoveryError(f"the policy's arm commands did not stop within {STOP_WAIT_S:g} s")
            tk["policy_stopped_after_s"] = round(self.clock() - t0, 3)
            S.operate.rec_start(takeover=True)
            recording = True
            tk["recording_after_s"] = round(self.clock() - t0, 3)
            S.operate._torque(True)
            if not S.monitor.call("hand_follow", True)[0]:
                raise RecoveryError("the retargeter did not switch on")
            if self.settle_s > 0:
                self.sleep(self.settle_s)
            ok, _ = S.monitor.call("resume")
            if not ok:
                raise RecoveryError("arm teleop did not start (no glove pose or no robot pose in the teleop node)")
            resumed = True
            tk["teleop_after_s"] = round(self.clock() - t0, 3)
        except Exception as exc:
            self._abort(str(exc), recording, resumed)
            raise RecoveryError("Take-over aborted: " + self.message)
        with self._lock:
            self.takeover, self.labels, self.phase = tk, dict(labels or {}), "operator"
            self.message, self.level = f"Operator has control ({tk['teleop_after_s'] * 1000:.0f} ms). Recover, place the cube, then press Stop.", "ok"
        return self.message

    def _abort(self, why, recording, resumed):
        """Policy stopped, arm holding, nothing recorded; the page shows why."""
        S = self.S
        try:
            if resumed or recording:
                S.operate.teleop_pause(relax=False)
            else:
                S.monitor.call("hand_follow", False)
        except Exception:
            pass
        if recording:
            try:
                S.operate.rec_stop(now=True)
                S.operate.rec_discard()
            except Exception:
                pass
        with self._lock:
            self.phase, self.level = "aborted", "bad"
            self.message = (f"{why}. The policy is stopped and the arm holds its position; nothing was recorded. "
                            "Fix the cause, then take over again or start the policy in card 4.")

    # -- after the operator's Stop ---------------------------------------------------------------------------------
    def demo_extras(self):
        """manifest.csv columns and the .meta.json entry of the recovery demo being saved."""
        tk = self.takeover or {}
        policy = f"{tk.get('run') or ''}/{(tk.get('ckpt') or '').rsplit('/', 1)[-1].rsplit('.', 1)[0]}".strip("/")
        columns = {"source": "policy_recovery", "policy": policy, "eval_run": tk.get("eval_run") or "",
                   "failure": failure_value(tk.get("failure"))}   # a label chosen during the tail; else empty
        return columns, {**tk, "session": self.session, "policy": policy}

    def cancel_resume(self):
        """Cancel the policy restart: during the save (the demo is still saved) or during the countdown after it."""
        with self._lock:
            if self.phase == "saving" and self.resume_at is not None:
                self.restart_cancelled, self.resume_at = True, None
                self.message, self.level = "Policy restart cancelled; the demo is still being saved.", ""
                return ""
            if self.phase != "resuming":
                raise RecoveryError("The policy is not about to start.")
            self.phase, self.resume_at = "idle", None
            self.message, self.level = "Policy restart cancelled. Start it in card 4, or take over again.", ""
        return ""

    def watch(self):
        """One step of the background loop (every 0.1 s)."""
        S = self.S
        if self.session is not None and not S.inference.running:
            with self._lock:
                lost = self.phase in ("operator", "saving")
                self.session, self.phase, self.resume_at = None, "off", None
                if lost:
                    self.message, self.level = "The recovery launch stopped during a take-over; an unsaved demo is lost.", "bad"
            return
        if not self.active:
            return
        now = self.clock()
        if self.phase == "operator" and S.operate.rec == "review":
            with self._lock:   # a label chosen during the tail is saved with the demo
                if self.pending_label is not None and self.takeover is not None:
                    self.takeover["failure"], self.pending_label = dict(self.pending_label), None
            columns, meta = self.demo_extras()
            labels = {**self.labels, "description": " ".join(("recovery " + str(self.labels.get("description") or "")).split())}
            with self._lock:   # the logger has stopped: the restart countdown runs from here, in parallel with the save
                self.phase = "saving"
                self.resume_at = None if self.restart_cancelled else now + self.resume_s
            try:
                S.operate.rec_save(labels, recovery=(columns, meta))
            except Exception as exc:
                with self._lock:
                    self.phase, self.resume_at, self.pending_label = "idle", None, None
                    self.message, self.level = f"The recovery demo was not saved: {exc}", "bad"
        elif self.phase == "operator" and S.operate.rec == "idle":   # recording gone without a stop (logger lost)
            with self._lock:
                self.phase, self.message, self.level = "idle", "The recording ended without a Stop; nothing was saved.", "bad"
        elif self.phase == "saving" and S.operate.rec == "idle":
            saved = S.operate.last_saved
            ok = bool(saved) and not str(S.operate.message).startswith(("Saving failed", "The logger could not save"))
            with self._lock:
                if ok:
                    tk = self.takeover or {}
                    self.last_demo = {"session": self.session, "file": saved, "eval_run": tk.get("eval_run"), "failure": failure_value(tk.get("failure")),
                                      "label": dict(tk.get("failure") or {"label": "", "provoked": False})}
                    if tk.get("eval_run"):
                        self.pending_links.append((tk["eval_run"], saved, now + 120.0))
                    if self.restart_cancelled or self.resume_at is None:
                        self.phase, self.resume_at = "idle", None
                        self.message, self.level = f"Saved {saved}. Policy restart cancelled: start it in card 4, or take over again.", "ok"
                    else:   # the countdown started at the logger's stop; the policy starts when it is over, and WARN_S after the save at the earliest
                        self.phase = "resuming"
                        self.resume_at = max(self.resume_at, now + WARN_S)
                        left = max(0.0, self.resume_at - now)
                        self.message, self.level = f"Saved {saved}." + (f" The policy starts again in {left:.0f} s." if left >= 0.5 else " The policy starts again."), "ok"
                else:
                    self.phase, self.resume_at, self.pending_label = "idle", None, None   # the label must not go to an older demo
                    self.message, self.level = f"The recovery demo was not saved: {S.operate.message}", "bad"
        if self.pending_label is not None and self.last_demo and self.phase not in ("operator", "saving", "taking_over"):
            label, self.pending_label = self.pending_label, None
            try:
                self._write_label(label)
            except RecoveryError as exc:
                self.message, self.level = str(exc), "bad"
        if self.phase == "resuming" and self.resume_at is not None and now >= self.resume_at:
            with self._lock:
                self.phase, self.resume_at = "idle", None
            try:
                note = S.policy_command("start")
                with self._lock:
                    self.phase, self.message, self.level = "policy", "Policy running again." + (f" {note}" if note else ""), "ok"
            except Exception as exc:
                with self._lock:
                    self.message, self.level = f"The policy was not started again: {exc}", "bad"
        elif self.phase in ("idle", "policy", "aborted"):
            on = bool(S.inference.policy_on)
            if on and self.phase != "policy":
                with self._lock:
                    self.phase = "policy"
                    if self.level == "bad":
                        self.message, self.level = "", ""
            elif not on and self.phase == "policy":
                with self._lock:
                    self.phase = "idle"
        self._link_runs(now)

    def _link_runs(self, now):
        """Write the recovery demo's name into the interrupted run's trial.json once that run is saved."""
        keep = []
        for trial_id, demo, give_up in self.pending_links:
            try:
                self.S.evals.annotate(trial_id, recovery_demo={"session": self.session, "file": demo})
            except Exception:
                if now < give_up:
                    keep.append((trial_id, demo, give_up))
        self.pending_links = keep

    def trial_meta(self):
        """For an evaluated run started in recovery mode: flagged, so comparisons can leave it out."""
        if not self.active:
            return None
        return {"session": self.session, "after_demo": (self.last_demo or {}).get("file")}

    def info(self):
        now = self.clock()
        return {
            "active": self.active, "session": self.session, "preview": self.preview, "phase": self.phase,
            "message": self.message, "level": self.level,
            "resume_in": max(0.0, self.resume_at - now) if self.phase in ("saving", "resuming") and self.resume_at is not None else None,
            "problems": self.problems() if self.active and self.phase in ("idle", "policy", "aborted") else [],
            "settle_s": self.settle_s, "failures": [{"key": k, "label": t} for k, t in FAILURES],
            # the label buttons: after the logger's stop, for the demo being saved (pending) or the last saved one
            "label": dict(self.pending_label) if self.pending_label is not None else (self.last_demo or {}).get("label"),
            "label_for": "pending" if self.phase in ("operator", "saving") else (self.last_demo or {}).get("file"),
            "takeover": self.takeover, "last_demo": self.last_demo, "min_free_gb": MIN_FREE_GB, "resume_s": self.resume_s,
        }
