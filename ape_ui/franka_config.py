"""The Franka end-effector and load settings this station always uses, and the comparison with the robot.

Why: on 2026-11-28 the flange-to-end-effector offset in Franka Desk was 10.34 cm instead of 0. All
demos were recorded with 0, so the policies got an arm pose 10 cm lower than anything they were
trained on and placed clearly fewer cubes. Nothing in the page showed it.

franka_standard.json holds the standard values. Three of them can be set from here, through the
controller's parameter services; the others exist only in Franka Desk:

  F_T_EE (flange to end effector) = F_T_NE (Desk only) x NE_T_EE (set_tcp_frame)
  EE_T_K (stiffness frame)          set_stiffness_frame
  load mass, centre, inertia        set_load
  hand mass, centre, inertia        Desk only

So a wrong offset in Desk is cancelled with NE_T_EE = inverse(F_T_NE) x standard F_T_EE. All
matrices are 4x4, stored column by column (16 numbers), as libfranka reports them.
"""
import csv
import json
import time
from pathlib import Path

STANDARD_FILE = Path(__file__).resolve().parent / "franka_standard.json"
TOL = 1e-4
FIELDS = (   # field, label, where it is set
    ("m_ee", "Hand mass (kg)", "desk"), ("f_x_cee", "Hand centre of mass (m)", "desk"), ("i_ee", "Hand inertia", "desk"),
    ("f_t_ee", "Flange to end-effector transform", "tcp"), ("ee_t_k", "End-effector to stiffness-frame transform", "stiffness"),
    ("m_load", "Load mass (kg)", "load"), ("f_x_cload", "Load centre of mass (m)", "load"), ("i_load", "Load inertia", "load"),
)
IDENTITY = [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]


def load_standard(path=None):
    """The standard values, or None when the file is missing or incomplete."""
    try:
        data = json.loads(Path(path or STANDARD_FILE).read_text())
        return {field: _flat(data[field]) if isinstance(data[field], list) else float(data[field]) for field, _, _ in FIELDS}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def _flat(value):
    return [float(v) for v in value] if isinstance(value, (list, tuple)) else [float(value)]


def _show(field, values):
    if len(values) == 1:
        return f"{values[0]:.3f}"
    if len(values) == 16:   # a transform: its translation in cm, and whether it is rotated
        rotated = any(abs(a - b) > TOL for a, b in zip(values[:12], IDENTITY[:12]))
        return "offset " + " / ".join(f"{v * 100:.2f}" for v in values[12:15]) + " cm" + (", rotated" if rotated else "")
    return "[" + ", ".join(f"{v:.3g}" for v in values) + "]"


def differences(standard, now):
    """The fields of `now` (as read from the robot state) that differ from the standard."""
    out = []
    for field, label, where in FIELDS:
        if field not in now:
            continue
        a, b = _flat(standard[field]), _flat(now[field])
        if len(a) != len(b) or any(abs(x - y) > TOL for x, y in zip(a, b)):
            out.append({"field": field, "label": label, "where": where, "standard": _show(field, a), "now": _show(field, b)})
    return out


def _mat(values):   # column-major 16 -> rows
    return [[values[c * 4 + r] for c in range(4)] for r in range(4)]


def _vec(rows):
    return [float(rows[r][c]) for c in range(4) for r in range(4)]


def _mul(a, b):
    return [[sum(a[r][k] * b[k][c] for k in range(4)) for c in range(4)] for r in range(4)]


def _inverse(m):
    """Inverse of a rigid transform: rotation transposed, translation turned back."""
    rot = [[m[c][r] for c in range(3)] for r in range(3)]
    t = [-sum(rot[r][k] * m[k][3] for k in range(3)) for r in range(3)]
    return [rot[0] + [t[0]], rot[1] + [t[1]], rot[2] + [t[2]], [0.0, 0.0, 0.0, 1.0]]


def tcp_frame(standard, now):
    """NE_T_EE that makes F_T_EE the standard one, given the F_T_NE that Desk holds now."""
    f_t_ne = now.get("f_t_ne") or []
    if len(f_t_ne) != 16 or abs(f_t_ne[15] - 1.0) > TOL:
        raise ValueError("The robot state has no usable flange-to-nominal-end-effector transform (F_T_NE).")
    return _vec(_mul(_inverse(_mat(f_t_ne)), _mat(standard["f_t_ee"])))


def check(now, standard=None):
    """What the page shows: state ok | bad | unknown, the differences, and which of them this page can set."""
    standard = standard if standard is not None else load_standard()
    if standard is None:
        return {"state": "unknown", "text": f"{STANDARD_FILE.name} is missing or incomplete, so the Franka settings cannot be checked.", "differences": []}
    if not now or any(field not in now for field, _, _ in FIELDS):
        return {"state": "unknown", "text": "The Franka controller is not running, so the end-effector settings cannot be read.", "differences": []}
    diffs = differences(standard, now)
    settable = [d for d in diffs if d["where"] != "desk"]
    if settable and "f_t_ne" not in now:   # without F_T_NE the tool frame cannot be computed
        settable = [d for d in settable if d["where"] != "tcp"]
    return {"state": "bad" if diffs else "ok", "differences": diffs, "read_at": now.get("read_at", ""),
            "can_set": bool(settable), "desk_only": [d["label"] for d in diffs if d not in settable],
            "text": "" if diffs else "The Franka end-effector settings are the standard ones."}


def offset_cm(params, field="f_t_ee"):
    """Translation of a transform in cm as "x / y / z", or "" when it is not there."""
    v = (params or {}).get(field) or []
    return " / ".join(f"{round(x * 100, 2) + 0.0:.2f}" for x in v[12:15]) if len(v) == 16 else ""   # + 0.0: no "-0.00"


def summary(params, standard=None):
    """Two short values for trials.csv: the flange-to-end-effector offset, and whether everything is standard."""
    state = check(params, standard)["state"] if params else "unknown"
    return {"ee_offset_cm": offset_cm(params), "franka_standard": {"ok": "yes", "bad": "NO"}.get(state, "")}


LOG_FIELDS = ["time", "standard", "differs_in", "m_ee", "f_x_cee", "f_t_ee_cm", "f_t_ne_cm", "ne_t_ee_cm", "ee_t_k_cm", "m_load", "values"]


class ChangeLog:
    """<data>/franka_config_log.csv: one row whenever the robot's end-effector or load settings differ from the last row.
    Written while APE and the controller run, with or without a recording, so a change by anyone shows up with the
    time APE first saw it. f_t_ne is what Franka Desk holds; ne_t_ee and ee_t_k are set through the controller."""

    KEYS = [f for f, _, _ in FIELDS] + ["f_t_ne", "ne_t_ee"]

    def __init__(self, path):
        self.path, self._last = Path(path), None

    def _key(self, params):
        return tuple(round(v, 4) + 0.0 for k in self.KEYS for v in _flat(params.get(k, [])))

    def _last_logged(self):
        try:
            with open(self.path, newline="") as f:
                rows = list(csv.DictReader(f))
            return self._key(json.loads(rows[-1]["values"])) if rows else None
        except (OSError, ValueError, KeyError):
            return None

    def note(self, params):
        """Call with every robot state read; writes only on a change. Returns True when a row was written."""
        try:
            key = self._key(params)
        except (TypeError, ValueError):
            return False
        if key == self._last:
            return False
        if self._last is None and key == self._last_logged():   # APE restarted, nothing changed
            self._last = key
            return False
        self._last = key
        state = check(params)
        row = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "standard": {"ok": "yes", "bad": "NO"}.get(state["state"], ""),
               "differs_in": "; ".join(d["label"] for d in state.get("differences", [])),
               "m_ee": round(float(params["m_ee"]), 4), "f_x_cee": " / ".join(f"{v:.3f}" for v in params["f_x_cee"]),
               "f_t_ee_cm": offset_cm(params), "f_t_ne_cm": offset_cm(params, "f_t_ne"), "ne_t_ee_cm": offset_cm(params, "ne_t_ee"),
               "ee_t_k_cm": offset_cm(params, "ee_t_k"), "m_load": round(float(params["m_load"]), 4),
               "values": json.dumps({k: params[k] for k in self.KEYS if k in params})}
        try:
            new = not self.path.is_file()
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", newline="") as f:
                w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
                if new:
                    w.writeheader()
                w.writerow(row)
            return True
        except OSError:
            return False
