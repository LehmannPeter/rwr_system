"""Target panel (bonus subtask 2.3): the target-colour command APE publishes on /task_description.

No ROS here; server.py publishes message() about 5 times per second and right after every change.

- Off (the default): nothing is published, recordings have no command, everything is as before.
- On: one target colour is current at any time. In Random mode APE picks it, among the colours that are in the
  arena, keeping the colours balanced (each pick comes from the colours picked least so far, up to one more);
  the operator follows the display. In Manual mode the operator sets it with the colour buttons.
- During a recording every change is logged with its time since the recording started, how it was made and
  how closed the hand looked at that moment (from the page's finger bars), and saved into the demo's
  .meta.json. The recorded topic itself is what training uses; the log is for checking.

- Auto next (off by default; Random mode only): when the cube tracker (place_detect.py, fed by server.py) sees
  the target cube released over its surface, placed() picks the next target at once, logged with source "auto".
  The Next button stays as the fallback for a release the tracker missed.

The choice of on/off, mode, auto next and colours in the arena is kept in APE's settings file across restarts.
"""
import json
import random
import threading
import time
from pathlib import Path

try:
    from faive_system.src.common.task_command import COLOURS, TOPIC
except ImportError:   # APE run from a checkout without the package installed
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src" / "common"))
    from task_command import COLOURS, TOPIC

MODES = ("random", "manual")
SETTING = "target"   # key in APE's settings file


class TargetError(Exception):
    pass


def update_settings(path, **values):
    """Merge values into APE's settings file (other keys stay)."""
    path = Path(path)
    try:
        data = json.loads(path.read_text())
        if not isinstance(data, dict):
            data = {}
    except Exception:
        data = {}
    data.update(values)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data, indent=2))
        tmp.replace(path)
    except OSError:
        pass


class Target:
    def __init__(self, settings_file, rng=None, clock=time.time):
        self.settings_file = Path(settings_file)
        self.rng = rng or random.Random()
        self.clock = clock
        self.topic = TOPIC
        self.lock = threading.Lock()
        self.on_change = None   # called after every change of what is published (server: publish at once)
        self.enabled, self.mode, self.present, self.auto = False, "random", list(COLOURS), False
        try:
            saved = json.loads(self.settings_file.read_text()).get(SETTING) or {}
            self.enabled = bool(saved.get("enabled", False))
            self.mode = saved.get("mode") if saved.get("mode") in MODES else "random"
            self.auto = bool(saved.get("auto", False))
            present = [c for c in COLOURS if c in (saved.get("present") or COLOURS)]
            self.present = present or list(COLOURS)
        except Exception:
            pass
        self.colour = None
        self.changed_at = None
        self.counts = {c: 0 for c in COLOURS}   # targets set since APE started, for the balance of Random mode
        self.rec_started = None   # time.time() of the running recording's start
        self.log = None           # changes during the running recording
        self.last_log = None      # the stopped recording's changes, written at save
        if self.enabled and self.mode == "random":
            self._pick("random")

    # -- settings ------------------------------------------------------------------------
    def _save(self):
        update_settings(self.settings_file, **{SETTING: {"enabled": self.enabled, "mode": self.mode, "present": self.present, "auto": self.auto}})

    def _changed(self):
        if self.on_change:
            try:
                self.on_change()
            except Exception:
                pass

    def set_enabled(self, on, recording=False):
        if recording:
            raise TargetError("Switch the target panel on or off only between recordings.")
        with self.lock:
            self.enabled = bool(on)
            if self.enabled and self.colour is None and self.mode == "random":
                self._pick("random")
            self._save()
        self._changed()
        return ""

    def set_mode(self, mode):
        if mode not in MODES:
            raise TargetError("Choose random or manual.")
        with self.lock:
            self.mode = mode
            if mode == "random" and self.enabled and self.colour is None:
                self._pick("random")
            self._save()
        self._changed()
        return ""

    def set_auto(self, on):
        with self.lock:
            self.auto = bool(on)
            self._save()
        return ""

    def placed(self, hand=None):
        """The cube tracker saw the target cube placed. Picks the next target if Auto next applies; True if it did."""
        with self.lock:
            if not (self.enabled and self.auto and self.mode == "random" and self.colour):
                return False
            self._pick("auto", None, hand)
        self._changed()
        return True

    def set_present(self, colours):
        present = [c for c in COLOURS if c in (colours or [])]
        if not present:
            raise TargetError("At least one cube colour must be in the arena.")
        with self.lock:
            self.present = present
            self._save()
            if self.enabled and self.mode == "random" and self.colour not in present and self.log is None:
                self._pick("random")   # between recordings only: during one, the operator decides when to change
        self._changed()
        return ""

    # -- the target ------------------------------------------------------------------------
    def _pick(self, source, colour=None, hand=None):
        """Set the target (lock held). Random: one of the colours in the arena picked least so far, up to one more."""
        if colour is None:
            low = min(self.counts[c] for c in self.present)
            colour = self.rng.choice([c for c in self.present if self.counts[c] <= low + 1])
        self.colour, self.changed_at = colour, self.clock()
        self.counts[colour] += 1
        if self.log is not None:
            entry = {"t": round(self.changed_at - self.rec_started, 2), "colour": colour, "source": source}
            if hand is not None:
                entry["hand_closed"] = round(float(hand), 2)
            self.log.append(entry)
        return colour

    def set(self, colour, hand=None):
        if not self.enabled:
            raise TargetError("The target panel is off.")
        if colour not in COLOURS:
            raise TargetError(f"Unknown colour {colour!r}.")
        with self.lock:
            self._pick("manual", colour, hand)
        self._changed()
        return ""

    def next(self, hand=None):
        """A new random target (the Next button, also in Manual mode)."""
        if not self.enabled:
            raise TargetError("The target panel is off.")
        with self.lock:
            self._pick("random", None, hand)
        self._changed()
        return ""

    def message(self):
        """The text to publish now, or None (panel off, or no target yet)."""
        return self.colour if self.enabled and self.colour else None

    # -- recordings ------------------------------------------------------------------------
    def check_can_record(self):
        if self.enabled and not self.colour:
            raise TargetError("The target panel is on but no target is set. Choose a colour first.")

    def recording_started(self, started):
        with self.lock:
            self.rec_started = started
            self.log = [{"t": 0.0, "colour": self.colour, "source": "start"}] if self.enabled else None
            self.last_log = None

    def recording_stopped(self):
        with self.lock:
            self.last_log, self.log, self.rec_started = self.log, None, None

    def demo_finished(self):
        """After save or discard: in Random mode the next demo starts with a new pick."""
        with self.lock:
            self.last_log = None
            if self.enabled and self.mode == "random":
                self._pick("random")
        self._changed()

    def meta(self):
        """For the saved demo's .meta.json: None if the panel was off during the recording."""
        if self.last_log is None:
            return None
        return {"topic": TOPIC, "classes": list(COLOURS), "colours_in_arena": list(self.present), "mode": self.mode,
                "auto_next": self.auto,
                "changes": list(self.last_log)}

    def info(self):
        now = self.clock()
        return {
            "enabled": self.enabled, "mode": self.mode, "present": list(self.present), "colours": list(COLOURS),
            "auto": self.auto,
            "colour": self.colour if self.enabled else None,
            "since": round(now - self.changed_at, 1) if self.changed_at and self.enabled else None,
            "changes": len(self.log) - 1 if self.log else 0,
            "log": (self.log or [])[-6:],
            "topic": TOPIC,
        }
