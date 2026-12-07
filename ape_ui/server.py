#!/usr/bin/env python3
"""APE UI: RWR26 Task 2 station dashboard, start/stop processes, logs, robot status,
teleop and recording controls.

Run from the ROS workspace so rclpy and the workspace messages are available:

    cd ~/rwr_humble_ws && pixi run python src/rwr_system/ape_ui/server.py

The page is NOT a safety device. The physical stop button stays the only stop.
"""
import argparse
import asyncio
import base64
import fcntl
import os
import pty
import re
import shutil
import signal
import struct
import subprocess
import termios
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path

import json
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles

HERE = Path(__file__).resolve().parent
sys_path_added = str(HERE)
import sys
if sys_path_added not in sys.path:
    sys.path.insert(0, sys_path_added)
from station_data import CAMERAS, DataError, Station, archive_settings, rotate_for_display, safe
from policy_checks import Policies, PolicyError
from eval_trials import EvalError, EvalTrials, LiveTracker
import eval_upload
from background import Background
import live_archive   # src/logger, on sys.path through background.py
from archive_job import record_archive
from target import Target, TargetError, update_settings
from placement import Guide, PlacementError
from place_detect import SIZE as PLACE_SIZE, PlaceDetector, hand_flex
import franka_config
import camera_shift
import recovery as recovery_mode
import station_check
import colour_switch
import demo_day
import grasp_watch
WORKSPACE = Path(os.environ.get("RWR_WS", Path.home() / "rwr_humble_ws"))
DATA = WORKSPACE / "data"  # raw/<session>/, processed/<session>_10hz/, datasets/<version>/, manifest.csv
RAW = DATA / "raw"
station = Station(WORKSPACE, DATA)
# Trained policies: <POLICIES>/<run>/config.yaml and <run>/checkpoints/*.pth, as rwr_il writes them under runs/
POLICIES = Path(os.environ.get("APE_POLICY_DIR", WORKSPACE / "policies"))
policies = Policies(WORKSPACE, DATA, POLICIES, station.hand_cfg_dir)
INFERENCE_LOGS = WORKSPACE / "inference_logs"  # written by the inference node, relative to the launch directory
POLICY_COMMAND_TOPIC = "/model_inference_command"
# Evaluation of policy runs: one folder per run with the videos, the signals and trial.json (eval_trials.py)
evals = EvalTrials(DATA / "eval", CAMERAS, previews=WORKSPACE / "work" / "eval_previews")
try:   # runs saved in the old flat layout move into <policy run>/<checkpoint>/<run id>/ (renames only)
    _moved, _problems = evals.migrate()
    if _moved or _problems:
        print(f"Evaluated runs: {len(_moved)} moved into the folders of their policy and checkpoint."
              + ("".join("\n  " + p for p in _problems)), flush=True)
except Exception as exc:
    print(f"Evaluated runs: the old folder layout could not be moved: {type(exc).__name__}: {exc}", flush=True)
franka_log = franka_config.ChangeLog(DATA / "franka_config_log.csv")   # a row whenever the robot's end-effector settings change
live = LiveTracker(CAMERAS[0])   # counts placed cubes from the workspace camera while a policy launch runs
demo = demo_day.DemoDay(WORKSPACE / "work" / "demo_day.json")   # Demo day card: graded runs, presets, scoreboard

ROS_ENV = {"ROS_DOMAIN_ID": os.environ.get("APE_ROS_DOMAIN_ID", "7"), "RMW_IMPLEMENTATION": "rmw_cyclonedds_cpp",
           # data unicast, multicast only for discovery: default multicast flooded the robot network with camera
           # images (80 MB/s) and caused communication_constraints_violation reflexes (2026-11-26, see cyclonedds.xml)
           "CYCLONEDDS_URI": os.environ.get("CYCLONEDDS_URI", "file://" + str(Path(__file__).resolve().parent / "cyclonedds.xml"))}
SIDE = "right"
START_POSE_FILE = Path(os.environ.get("APE_START_POSE_FILE", Path.home() / ".ros" / f"teleop_start_pose_{SIDE}.json"))
MAX_MOVE_M = 0.80  # sanity limit for the smooth moves (they travel at about 10 cm/s)
CENTER_ADJUST_FILE = Path(os.environ.get("APE_CENTER_ADJUST_FILE", Path.home() / ".ros" / f"teleop_center_adjust_{SIDE}.json"))
# Franka joint limits in radians (lower, upper), for the "close to a joint limit" warnings
JOINT_LIMITS = [(-2.8973, 2.8973), (-1.7628, 1.7628), (-2.8973, 2.8973), (-3.0718, -0.0698), (-2.8973, 2.8973), (-0.0175, 3.7525), (-2.8973, 2.8973)]
# Station correction read by the teleop node at every resume: {"yaw_deg": 180} reverses sideways and forward/back
COIL_ADJUST_FILE = Path(os.environ.get("APE_COIL_ADJUST_FILE", Path.home() / ".ros" / f"teleop_coil_adjust_{SIDE}.json"))
SETTINGS_FILE = Path(os.environ.get("APE_SETTINGS_FILE", Path.home() / ".ros" / "ape_ui_settings.json"))
HAND_SETTLE_S = 1.0  # "Start teleop + recording": time for the fingers to reach the glove pose before the arm and the recording start
CENTER_POS = (0.45, 0.0, 0.40)  # must match the teleop node's center_position parameter
# Open hand for the next policy run (2026-12-06): Move to center also opens the hand and, while a live policy launch
# is up, keeps it powered and open until Start policy, at most HAND_OPEN_HOLD_S. Without it every run started with the
# hand wherever it went limp after the last run (closure 0.12-0.52), unlike the demos, which start open.
INFERENCE_CFG = HERE.parent / "experiments" / "cfgs" / "inference_config_cube_sorting.yaml"
HAND_OPEN_HOLD_S = 120.0   # motor cooling: never hold the hand open longer than this without a policy start
# Drop poses: mean measured hand position at the release over each colour's surface (arena pose a0, s02-s20),
# 4 cm higher, with the center pose's orientation. Must match the teleop node's drop_<colour>_position + drop_raise.
DROP_RAISE_M = 0.0   # 4 cm until 2026-12-01; now the mean release height itself
DROP_POS = {c: (x, y, z + DROP_RAISE_M) for c, (x, y, z) in
            {"red": (0.669, 0.039, 0.301), "blue": (0.441, 0.236, 0.262), "yellow": (0.496, -0.180, 0.274)}.items()}
# Mean heading of the hand at those releases (deg about the vertical axis from world x, + = anticlockwise from above);
# the hand stays horizontal (palm down). Must match the teleop node's drop_<colour>_yaw_deg.
DROP_YAW_DEG = {"red": 0.0, "blue": 53.1, "yellow": -16.9}   # red: measured +5.4, set to 0 (user, 2026-12-01)
AFTER_STOP = ("off", "center", "start", "drop_red", "drop_blue", "drop_yellow", "drop_label")
# "Keep recording after Stop": the logger stops this long after the press. 2.0 s = one action chunk (rwr_il T_target 20 at 10 Hz):
# an episode's last 20 frames are never training observations, so the tail is only the targets of the last moves before
# the press. Configurable per station: "stop_tail_s" in the settings file (0.5-10 s).
STOP_TAIL_S = 2.0

NUC_HOST = "paco"
FRANKA_PARAM_SERVICES = f"/{NUC_HOST}/{SIDE}_param_service_server"   # set_tcp_frame, set_stiffness_frame, set_load
NUC_ENTER_CONTAINER = "cd ~/multipanda_ros2 && ./run"
# The robot's address is station-specific and must stay out of git (rwr_system/CLAUDE.md). It is kept in
# static/local/station.json as {"robot_ip": "..."}: "local/" is git-ignored, and the page reads the same file
# for its Franka Desk button.
STATION_FILE = HERE / "static" / "local" / "station.json"


def robot_ip():
    """The Franka's address, or "" when it is not set on this machine. Read at every use, so setting it needs no restart."""
    try:
        value = str(json.loads(STATION_FILE.read_text()).get("robot_ip") or "").strip()
    except (OSError, ValueError, AttributeError):
        return ""
    return value if re.fullmatch(r"[0-9A-Za-z.:-]+", value) else ""  # it is typed into a shell on the NUC


def nuc_launch():
    """The command typed into the NUC container to start the controller, or "" when the robot's address is not set."""
    ip = robot_ip()
    if not ip:
        return ""
    # The marker is split with quotes so the typed command does not itself match the marker.
    return (
        "source ~/multipanda_ws/install/setup.bash; "
        'if pgrep -af ros2_control_node; then echo UI_OLD"_"CONTROLLER; '
        f"else ros2 launch franka_bringup multimode_franka.launch.py robot_ip_1:={ip}; fi"
    )

ANSI = re.compile(r"\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)|\x1b\[[0-9;?]*[ -/]*[@-~]|\x1b[=>()][0-9A-B]?")
PROMPT_CONTAINER = re.compile(r"developer@[\w.-]+:[^\n]*[$#] $")
PROMPT_ANY = re.compile(r"[\w.-]+@[\w.-]+:[^\n]*[$#] $")
DATASET_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")


class PtyProcess:
    """A command running in its own pseudo-terminal, with a replayable output buffer."""

    MAX_BYTES = 2_000_000

    def __init__(self, name):
        self.name = name
        self.pid = None
        self.fd = None
        self.exit_code = None
        self.started_at = None
        self.stopping = False
        self.command = ""
        self._chunks = []  # (seq, bytes)
        self._seq = 0
        self._size = 0
        self._lock = threading.Lock()

    # -- lifecycle ---------------------------------------------------------
    @property
    def running(self):
        return self.pid is not None

    def start(self, argv, cwd=None, env=None):
        if self.running:
            raise RuntimeError(f"{self.name} is already running")
        self.exit_code = None
        self.stopping = False
        self.command = " ".join(argv)
        self._append(f"\r\n\x1b[36m--- {time.strftime('%H:%M:%S')} starting: {self.command} ---\x1b[0m\r\n".encode())
        full_env = dict(os.environ)
        full_env.update(env or {})
        full_env.setdefault("TERM", "xterm-256color")
        pid, fd = pty.fork()
        if pid == 0:  # child: becomes session leader with the pty as controlling terminal
            try:
                if cwd:
                    os.chdir(cwd)
                os.execvpe(argv[0], argv, full_env)
            finally:
                os._exit(127)
        self.pid, self.fd = pid, fd
        self.started_at = time.time()
        self.resize(40, 160)
        threading.Thread(target=self._reader, args=(pid, fd), daemon=True).start()

    def _reader(self, pid, fd):
        while True:
            try:
                data = os.read(fd, 65536)
            except OSError:
                data = b""
            if not data:
                break
            self._append(data)
            self.on_output(data)
        try:
            _, status = os.waitpid(pid, 0)
            code = os.waitstatus_to_exitcode(status)
        except ChildProcessError:
            code = None
        try:
            os.close(fd)
        except OSError:
            pass
        self.exit_code = code
        self.pid, self.fd = None, None
        self._append(f"\r\n\x1b[36m--- {time.strftime('%H:%M:%S')} ended (exit code {code}) ---\x1b[0m\r\n".encode())
        self.on_exit()

    def on_output(self, data):
        pass

    def on_exit(self):
        pass

    # -- I/O ---------------------------------------------------------------
    def _append(self, data):
        with self._lock:
            self._seq += 1
            self._chunks.append((self._seq, data))
            self._size += len(data)
            while self._size > self.MAX_BYTES and len(self._chunks) > 1:
                self._size -= len(self._chunks.pop(0)[1])

    def read_since(self, seq):
        with self._lock:
            return [(s, d) for s, d in self._chunks if s > seq]

    def write(self, data: bytes):
        if self.fd is not None:
            os.write(self.fd, data)

    def resize(self, rows, cols):
        if self.fd is not None:
            fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))

    def interrupt(self):
        """Same as pressing Ctrl-C in the terminal."""
        self.write(b"\x03")

    def stop(self, grace=20.0):
        """Ctrl-C, then escalate if the process does not exit. Returns immediately."""
        if not self.running or self.stopping:
            return
        self.stopping = True
        pid = self.pid
        self.interrupt()

        def escalate():
            for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 8.0)):
                end = time.time() + wait
                while time.time() < end:
                    if self.pid != pid:
                        return
                    time.sleep(0.2)
                try:
                    self._append(f"\r\n\x1b[33m--- no exit yet, sending {sig.name} ---\x1b[0m\r\n".encode())
                    os.killpg(pid, sig)
                except ProcessLookupError:
                    return

        threading.Thread(target=escalate, daemon=True).start()

    def info(self):
        return {
            "running": self.running,
            "stopping": self.stopping and self.running,
            "exit_code": self.exit_code,
            "started_at": self.started_at if self.running else None,
            "command": self.command,
            "age": (time.time() - self.started_at) if self.running and self.started_at else None,
            "hand": getattr(self, "hand", None),
            "mode": getattr(self, "mode", None),
        }


class NucSession(PtyProcess):
    """ssh session to the NUC. The user gives the password; the rest is automated.

    States: disconnected -> connecting -> password -> auth -> host -> container -> launching -> running
    The ssh session stays open after the controller stops, so a restart needs no password.
    """

    WARN_PATTERNS = ("libfranka", "aborted by reflex", "rejected", "[ERROR]", "[FATAL]", "Controller already loaded", "User stopped")

    def __init__(self):
        super().__init__("nuc")
        self.state = "disconnected"
        self.auto = False  # continue automatically to the controller launch
        self.warnings = []
        self.note = ""
        self.auth_failures = 0  # passwords ssh refused in this login attempt
        self._tail = ""
        self._sent_for = None

    def connect(self, auto=True):
        self.auto = auto
        self.warnings, self.note, self._tail, self._sent_for = [], "", "", None
        self.auth_failures = 0
        self.state = "connecting"
        self.start(["ssh", "-tt", "-o", "ServerAliveInterval=15", NUC_HOST])

    def start_controller(self):
        if not self.running:
            self.connect(auto=True)
            return
        if self.state in ("launching", "running"):
            raise RuntimeError("The controller is already starting or running")
        self.auto = True
        self.warnings, self.note, self._sent_for = [], "", None
        if self.state in ("host", "container"):
            self.write(b"\n")  # prints a fresh prompt, which triggers the next step

    def submit_password(self, password):
        """Answer ssh's password prompt. Only while ssh asks: anywhere else the text would
        land in a shell, where it is shown and kept in the history."""
        if self.state != "password":
            raise RuntimeError("The NUC is not asking for a password right now.")
        self._tail = ""   # the old prompt must not count as a new one
        self.state = "auth"
        self.write(password.encode() + b"\n")

    def stop_controller(self):
        self.auto = False
        self.restart_pending = False
        self.interrupt()

    def restart_controller(self):
        """One click for Stop controller + Start controller: needed after a reflex or the stop button."""
        if not self.running or self.state not in ("launching", "running"):
            self.start_controller()
            return
        self.warnings, self.note, self._sent_for = [], "", None
        self.auto = False
        self.restart_pending = True   # launch again as soon as the container prompt is back
        self.interrupt()

    def _send(self, key, command):
        if self._sent_for == key:
            return
        self._sent_for = key
        self._tail = ""
        self.write(command.encode() + b"\n")

    def on_output(self, data):
        text = ANSI.sub("", data.decode(errors="replace")).replace("\r", "")
        self._tail = (self._tail + text)[-4000:]
        tail = self._tail

        for line in text.split("\n"):
            if any(p in line for p in self.WARN_PATTERNS) and line.strip() not in self.warnings:
                self.warnings = (self.warnings + [line.strip()[:300]])[:6]  # keep the first ones: they are the cause

        if "UI_OLD_CONTROLLER" in text:
            self.auto = False
            self.note = "An old controller is still running on the NUC. Wait a few seconds and press Start again."
        if "Connection to FCI refused" in text:
            self.note = "FCI is not active. Activate FCI in Franka Desk, then press Start controller again."
        elif "aborted by reflex" in text:
            self.note = "A reflex stopped the arm. Follow the recovery steps in the robot card, then restart the controller."
        elif '("User stopped")' in text or "(User stopped)" in text:
            self.note = "The black stop button is pressed. Release it fully, then restart the controller."
        if "Configured and activated multi_mode_controller" in text:
            self.state = "running"
        if self.state in ("password", "auth") and "Permission denied" in text:
            self.auth_failures += 1
        if re.search(r"password:\s*$", tail, re.I) or "passphrase" in tail[-80:].lower():
            self.state = "password"
            return
        if PROMPT_CONTAINER.search(tail):
            self.state = "container"
            if getattr(self, "restart_pending", False):
                self.restart_pending = False
                self.auto = True
                self._sent_for = None
                time.sleep(1.0)   # give the old controller a moment to release the robot
            if self.auto:
                launch = nuc_launch()
                if launch:
                    self.state = "launching"
                    self._send("launch", launch)
                else:
                    self.note = f"The robot's address is not set on this laptop. Write it into {STATION_FILE} (see the README), then press Start controller again."
                    self._sent_for = None
                self.auto = False  # never relaunch by itself after a stop or a crash
            else:
                self._sent_for = None
        elif PROMPT_ANY.search(tail):
            self.state = "host"
            if self.auto:
                self._send("enter", NUC_ENTER_CONTAINER)

    def on_exit(self):
        if not self.stopping:  # ssh gave up by itself: say why, the terminal may be folded away
            if self.state in ("password", "auth") and self.auth_failures:
                self.note = "The NUC refused the password too often and closed the connection. Press Start controller to try again."
            elif self.state == "connecting":
                last = next((l.strip() for l in reversed(self._tail.split("\n")) if l.strip()), "")
                self.note = "Could not connect to the NUC" + (f": {last[:200]}" if last else ".")
        self.state, self.auto = "disconnected", False
        self.restart_pending = False

    def info(self):
        d = super().info()
        if self.state != getattr(self, "_last_state", None):
            self._last_state, self._state_since = self.state, time.time()
        d.update(state=self.state, warnings=self.warnings, note=self.note, state_age=time.time() - self._state_since,
                 auth_failures=self.auth_failures)
        return d


class ControlError(Exception):
    pass


def summarise_timing(samples, now, window=10.0, since=None):
    """samples: (arrival time, step ms, oldest observation ms, allowed ms, model ran, published) per policy step.
    A step in which the model ran is a "prediction"; the others read the stored plan and take almost no time."""
    recent = [s for s in samples if now - s[0] <= window]
    if not recent:
        return None
    runs = [s for s in recent if s[4]] or recent
    times = sorted(s[1] for s in runs)
    session = [s for s in samples if since is None or s[0] >= since]
    return {
        "limit_ms": round(recent[-1][3]),
        "predict_ms": round(times[len(times) // 2]),          # typical time of one prediction
        "predict_max_ms": round(times[-1]),
        "age_max_ms": round(max(s[2] for s in runs)),         # oldest reading when a prediction was finished: this is what the limit applies to
        "predictions": len(runs),
        "steps": len(recent),
        "dropped": sum(1 for s in recent if not s[5]),
        "dropped_total": sum(1 for s in session if not s[5]),
        "predict_max_total_ms": round(max((s[1] for s in session if s[4]), default=0)),
        "age": round(now - recent[-1][0], 1),
    }


class InferenceProc(PtyProcess):
    """The policy inference launch. The inference node does not report its state on a topic,
    so what it is doing is read from its log."""

    ERROR_MARKS = ("Traceback", "Error:", "[ERROR]", "[FATAL]", "process has died")

    def __init__(self):
        super().__init__("inference")
        self.preview, self.run, self.ckpt, self.arm_init = True, None, None, False
        self.red_run, self.red_ckpt = None, None   # colour switch: the policy run for a red cube (run, ckpt above: all others)
        self.spec = {}             # colour switch: colour -> (run, ckpt) of that colour's specialist (red as above; blue, yellow since 2026-12-07)
        self.init_pose = None      # where this launch's init_arm goes: the center pose as [x, y, z, qx, qy, qz, qw]
        self.grasp_reset = 0       # failed-grasp check of this launch (GraspGuard): failed grasps in a row before the arm goes back (0 = off)
        self._clear()

    def _clear(self):
        self.policy_on = False     # between the node's "Policy started." and "Policy stopped."
        self.policy_since = None
        self.init = ""             # arm move to the center pose: "", "moving", "done" or "failed: <why>"
        self.problems = []         # the first error lines of the log: they are the cause
        self.pauses, self.last_pause = 0, None   # "Policy output paused" warnings since the policy was started
        self.slow = 0
        self.note = ""
        self.marked = False        # recorded as "tried in preview"
        self._rest = ""
        self._seen_none = False    # no listener of a previous launch is left on the command topic
        self._init_asked = None    # when APE asked for the move to the center pose, until the node confirms it
        self.log_file = None       # the inference node's own log of the current policy start
        self.active = None         # colour switch: "red" or "main", which policy the node started last (from its log)
        self.switch = None         # colour switch: the last decision at Start policy (colour_switch.collect)
        self.switch_fresh = False  # the decision was made for the start the node reports next (else it was started elsewhere)

    def begin(self, argv, run, ckpt, preview, arm_init, init_pose=None, red=None, spec=None, grasp_reset=0):
        if self.running:
            raise RuntimeError("The policy launch is already running")
        self._clear()
        self.run, self.ckpt, self.preview, self.arm_init = run, ckpt, bool(preview), bool(arm_init)
        self.spec = {c: tuple(v) for c, v in (spec or {}).items() if c in colour_switch.COLOURS and v}
        if red:
            self.spec["red"] = tuple(red)
        self.red_run, self.red_ckpt = self.spec.get("red", (None, None))
        self.init_pose = list(init_pose) if arm_init and init_pose else None
        self.grasp_reset = int(grasp_reset or 0)
        self.argv = list(argv)   # what was started (read by the tests)
        self.start(argv, cwd=WORKSPACE, env=ROS_ENV)

    def on_output(self, data):
        lines = (self._rest + ANSI.sub("", data.decode(errors="replace")).replace("\r", "")).split("\n")
        self._rest = lines.pop()[-2000:]
        for line in lines:
            if "Started new log file:" in line:
                self.log_file = line.split("Started new log file:", 1)[1].strip()
            if "Policy started." in line:
                self.policy_on, self.policy_since, self.pauses, self.last_pause, self.slow, self.note = True, time.time(), 0, None, 0, ""
                grasp_guard.policy_started()
                which = re.search(r"Running the (\w+) policy", line)
                self.active = which.group(1) if which and which.group(1) in self.spec else "main"
                if not self.switch_fresh:   # started from a terminal: the camera was not asked for this run
                    self.switch = None
                self.switch_fresh = False
            elif "Policy stopped." in line:
                self.policy_on = False
            elif "Arm initialization started" in line:
                self.init, self._init_asked = "moving", None
            elif "Arm reached init pose" in line:
                self.init = "done"
            elif "Arm initialization stopped:" in line:
                self.init = "failed: " + line.split("Arm initialization stopped:", 1)[1].strip().rstrip(".")
            elif "init_arm requires" in line:
                self.init = "failed: the inference node refused the move"
            if "Policy output paused:" in line:   # the node prints this at most every 2 s
                self.pauses += 1
                self.last_pause = (time.time(), line.split("Policy output paused:", 1)[1].strip()[:200])
            elif "Policy execution is too slow" in line:
                self.slow += 1
            elif any(m in line for m in self.ERROR_MARKS) and "Arm initialization stopped" not in line:
                text = line.strip()[-300:]
                if text not in self.problems:
                    self.problems = (self.problems + [text])[:6]

    def on_exit(self):
        self.policy_on = False
        if self.init == "moving":
            self.init = ""

    def ask_init(self):
        self.init, self._init_asked = "moving", time.time()

    def active_policy(self):
        """(run, ckpt) of the policy the node runs, or ran last: a colour's specialist only when the colour switch started it."""
        return self.spec.get(self.active, (self.run, self.ckpt))

    def node_ready(self):
        """True once the inference node of THIS launch listens for commands: it does so after its policy is loaded.
        A listener left over from a launch stopped a moment ago does not count."""
        count = monitor.policy_listeners() if monitor and self.running else 0
        if not count:
            self._seen_none = self.running
        if self.init == "moving" and self._init_asked and time.time() - self._init_asked > 3.0:
            self.init, self._init_asked = "failed: the inference node did not answer", None
        return bool(count and (self._seen_none or (self.started_at and time.time() - self.started_at > 15.0)))

    def info(self):
        d = super().info()
        d.update(
            preview=self.preview, run=self.run, ckpt=self.ckpt, arm_init=self.arm_init,
            red_run=self.red_run, red_ckpt=self.red_ckpt, active=self.active, switch=self.switch,
            blue_run=self.spec.get("blue", (None, None))[0], blue_ckpt=self.spec.get("blue", (None, None))[1],
            yellow_run=self.spec.get("yellow", (None, None))[0], yellow_ckpt=self.spec.get("yellow", (None, None))[1],
            specialists={c: {"run": r, "ckpt": k} for c, (r, k) in self.spec.items()},
            switch_now=switch_view.info(specialists=tuple(self.spec)) if self.spec and self.running and not self.policy_on else None,
            init_target="center" if self.arm_init and self.init_pose else None, policy_on=self.policy_on and self.running,
            policy_for=(time.time() - self.policy_since) if self.policy_on and self.policy_since else None,
            init=self.init, problems=self.problems, pauses=self.pauses, slow=self.slow, note=self.note,
            grasp_reset=self.grasp_reset, grasp=grasp_guard.info() if self.running and self.grasp_reset else None,
            last_pause={"age": time.time() - self.last_pause[0], "text": self.last_pause[1]} if self.last_pause else None,
            node_ready=self.node_ready(),
            producing=bool(monitor and monitor.policy_running),
            timing=monitor.policy_timing(since=self.policy_since) if monitor and self.policy_on and self.running else None,
        )
        return d


class RosMonitor:
    """ROS node in a background thread: reads status, and calls the same services the
    keyboard runner calls. It never publishes arm or hand commands itself."""

    SERVICES = {
        "resume": (f"/franka_teleop/{SIDE}/resume", "Trigger"),
        "pause": (f"/franka_teleop/{SIDE}/pause", "Trigger"),
        "move2init": (f"/franka_teleop/{SIDE}/move2init", "Trigger"),
        "move2center": (f"/franka_teleop/{SIDE}/move2center", "Trigger"),
        "move2drop_red": (f"/franka_teleop/{SIDE}/move2drop_red", "Trigger"),
        "move2drop_blue": (f"/franka_teleop/{SIDE}/move2drop_blue", "Trigger"),
        "move2drop_yellow": (f"/franka_teleop/{SIDE}/move2drop_yellow", "Trigger"),
        "accurate": (f"/franka_teleop/{SIDE}/set_accurate_mode", "SetBool"),
        "set_start": (f"/franka_teleop/{SIDE}/set_start_pose_here", "Trigger"),
        "hand_follow": (f"/{SIDE}/retargeter/set_enabled", "SetBool"),
        "hand_torque": (f"/{SIDE}/hand/set_torque_enabled", "SetBool"),
        "rec_start": ("/demo_logger/start_recording", "Trigger"),
        "rec_stop": ("/demo_logger/stop_recording", "Trigger"),
        "rec_save": ("/demo_logger/save_recording", "Trigger"),
    }

    MODES = {0: "other", 1: "idle", 2: "ready", 3: "guiding", 4: "reflex", 5: "user_stopped", 6: "recovering"}

    def __init__(self):
        self.ok = False
        self.error = ""
        self.robot = {}
        self.robot_stamp = 0.0
        self.checks = {}
        self._glove_last = None
        self._glove_msgs = []
        self._glove_updates = []
        self._cmd_times = []
        self._hand_times = []
        self.arm_pos = None
        self.arm_stamp = 0.0
        self.tele = {}       # latest values per stream, for the live panels
        self.stamps = {}     # stream name -> recent arrival times, for the rates
        self.frames = {}     # camera name -> (arrival time, latest Image message)
        self.timing = []     # policy steps: (arrival time, step ms, oldest observation ms, allowed ms, model ran, published)
        self.move_until = 0.0  # a smooth move started from this page is in progress until then
        self.move_what = ""
        self._clients = {}
        self._franka_clients = {}
        self._ee_logged = 0.0
        self._node = None
        self.ee_params = None
        self._srv_types = {}
        self._policy_pub = None
        self._task_pub = None
        self._hand_pub = None
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        try:
            os.environ.update(ROS_ENV)
            import rclpy
            from franka_msgs.msg import FrankaState
            from geometry_msgs.msg import PoseStamped
            from std_msgs.msg import Float32MultiArray, String
            from std_srvs.srv import SetBool, Trigger
            from rclpy.executors import ExternalShutdownException
            from rclpy.signals import SignalHandlerOptions

            rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
            node = rclpy.create_node("ape_ui_monitor")
            self._node = node

            def mark(name):
                self.stamps.setdefault(name, []).append(time.time())

            def on_state(msg):
                mark("arm_state")
                self.tele["franka"] = {
                    "q": [round(float(v), 4) for v in msg.q],
                    "dq": [round(float(v), 4) for v in msg.dq],
                    "tau": [round(float(v), 3) for v in msg.tau_j],
                    "tau_ext": [round(float(v), 3) for v in msg.tau_ext_hat_filtered],
                    "wrench": [round(float(v), 2) for v in msg.o_f_ext_hat_k],
                    "joint_contact": [int(v > 0) for v in msg.joint_contact],
                    "joint_collision": [int(v > 0) for v in msg.joint_collision],
                    "cart_contact": [int(v > 0) for v in msg.cartesian_contact],
                    "cart_collision": [int(v > 0) for v in msg.cartesian_collision],
                    "m_ee": round(float(msg.m_ee), 3),
                    "com_ee": [round(float(v), 3) for v in msg.f_x_cee],
                    "m_load": round(float(msg.m_load), 3),
                }
                # End-effector and load parameters as set in Franka Desk; stored with every saved demo.
                self.ee_params = {
                    "m_ee": float(msg.m_ee), "f_x_cee": [float(v) for v in msg.f_x_cee], "i_ee": [float(v) for v in msg.i_ee],
                    "f_t_ee": [float(v) for v in msg.f_t_ee], "ee_t_k": [float(v) for v in msg.ee_t_k],
                    # F_T_EE = F_T_NE (Desk only) x NE_T_EE (set at run time): tells where an offset comes from
                    "f_t_ne": [float(v) for v in msg.f_t_ne], "ne_t_ee": [float(v) for v in msg.ne_t_ee],
                    "m_load": float(msg.m_load), "f_x_cload": [float(v) for v in msg.f_x_cload], "i_load": [float(v) for v in msg.i_load],
                    "read_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                }
                now_t = time.time()
                if now_t - self._ee_logged > 1.0:   # the state arrives up to 1000 times per second
                    self._ee_logged = now_t
                    franka_log.note(self.ee_params)   # one row in data/franka_config_log.csv whenever a value changed

                def active(errors):
                    return [f for f in errors.get_fields_and_field_types() if getattr(errors, f) is True]

                self.robot = {
                    "mode": self.MODES.get(msg.robot_mode, "other"),
                    "mode_id": int(msg.robot_mode),
                    "success_rate": float(msg.control_command_success_rate),
                    "current_errors": active(msg.current_errors),
                    "last_motion_errors": active(msg.last_motion_errors),
                }
                self.robot_stamp = time.time()
                if evals.rec is not None:
                    fr = self.tele["franka"]
                    evals.feed("franka_q", fr["q"]), evals.feed("franka_dq", fr["dq"]), evals.feed("franka_tau", fr["tau"])
                    evals.feed("franka_tau_ext", fr["tau_ext"]), evals.feed("franka_wrench", fr["wrench"])
                    evals.feed("robot_mode", [int(msg.robot_mode)])

            def pose7(msg):
                p, o = msg.pose.position, msg.pose.orientation
                return [round(v, 4) for v in (p.x, p.y, p.z, o.x, o.y, o.z, o.w)]

            def floats(name, digits):
                def cb(msg):
                    mark(name)
                    self.tele[name] = [round(float(v), digits) for v in msg.data]
                    evals.feed(name, self.tele[name])
                return cb

            def on_cmd(msg):
                self._cmd_times.append(time.time())
                mark("arm_cmd")
                self.tele["arm_cmd"] = pose7(msg)
                evals.feed("arm_cmd", self.tele["arm_cmd"])

            def on_hand_cmd(msg):
                self._hand_times.append(time.time())
                mark("hand_cmd")
                self.tele["hand_cmd"] = [round(float(v), 4) for v in msg.data]
                evals.feed("hand_cmd", self.tele["hand_cmd"])

            def on_image(cam):
                def cb(msg):
                    mark(cam)
                    self.frames[cam] = (time.time(), msg)
                    stcheck.feed_frame(cam, msg.width, msg.height)
                    evals.feed_frame(cam, msg)
                    if cam == live.cam:
                        live.feed(msg)
                return cb

            def on_glove(msg):
                mark("glove")
                now = time.time()
                p = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
                self._glove_msgs.append(now)
                if p != self._glove_last:
                    self._glove_updates.append(now)
                    self._glove_last = p

            def on_timer():
                now = time.time()
                self._glove_msgs = [t for t in self._glove_msgs if now - t < 3]
                self._glove_updates = [t for t in self._glove_updates if now - t < 3]
                for name, times in list(self.stamps.items()):
                    self.stamps[name] = [t for t in times if now - t < 3.0][-400:]
                self._cmd_times = [t for t in self._cmd_times if now - t < 1.0]
                self._hand_times = [t for t in self._hand_times if now - t < 1.0]
                listeners = node.get_subscriptions_info_by_topic(f"/{SIDE}/arm/end_effector_pose_cmd")
                self.checks = {
                    "controller_listening": sum(1 for i in listeners if i.node_namespace.startswith("/paco")),
                    "teleop_publishing": node.count_publishers(f"/{SIDE}/arm/end_effector_pose_cmd"),
                    "arm_cmd_hz": len(self._cmd_times),
                    "hand_cmd_hz": len(self._hand_times),
                    "services": {k: c.service_is_ready() for k, c in self._clients.items()},
                    "cameras": {c: node.count_publishers(f"/oakd_{c}/color") for c in ("front_view", "wrist_view")},
                    "glove_publish_hz": round(len(self._glove_msgs) / 3, 1),
                    "glove_update_hz": round(len(self._glove_updates) / 3, 1),
                    "nodes": sorted(n for n in node.get_node_names() if not n.startswith("_") and n != "ape_ui_monitor"),
                }

            node.create_subscription(FrankaState, "/paco/franka_robot_state_broadcaster/robot_state", on_state, 5)
            node.create_subscription(PoseStamped, f"/ingress/{SIDE}/wrist", on_glove, 50)
            node.create_subscription(PoseStamped, f"/{SIDE}/arm/end_effector_pose_cmd", on_cmd, 50)

            def on_arm(msg):
                self.arm_pos = (msg.pose.position.x, msg.pose.position.y, msg.pose.position.z)
                self.arm_stamp = time.time()
                mark("arm_pose")
                self.tele["arm"] = pose7(msg)
                evals.feed("arm", self.tele["arm"])

            node.create_subscription(PoseStamped, f"/{SIDE}/arm/end_effector_pose", on_arm, 5)
            node.create_subscription(Float32MultiArray, f"/{SIDE}/hand/policy_output", on_hand_cmd, 50)
            node.create_subscription(Float32MultiArray, f"/{SIDE}/hand/joint_position_from_motor", floats("hand", 4), 5)
            node.create_subscription(Float32MultiArray, f"/{SIDE}/hand/motor_current", floats("hand_current", 0), 5)
            node.create_subscription(Float32MultiArray, f"/{SIDE}/hand/motor_temperature", floats("hand_temp", 0), 5)

            def on_policy_arm(msg):   # what the policy outputs; in preview it goes nowhere else
                mark("policy_arm")
                self.tele["policy_arm"] = pose7(msg)
                evals.feed("policy_arm", self.tele["policy_arm"])

            node.create_subscription(PoseStamped, "/policy_inference/actions_arm", on_policy_arm, 10)

            def on_policy_hand(msg):   # one message per policy step
                mark("policy_hand")
                self.tele["policy_hand"] = [round(float(v), 4) for v in msg.data]
                evals.feed("policy_hand", self.tele["policy_hand"])
                grasp_guard.feed(self.tele["policy_hand"])

            node.create_subscription(Float32MultiArray, "/policy_inference/actions_hand", on_policy_hand, 10)

            def on_policy_timing(msg):   # one per policy step, from the inference node
                if len(msg.data) >= 5:
                    self.timing = (self.timing + [(time.time(), *[float(v) for v in msg.data[:5]])])[-3000:]
                    evals.feed("policy_timing", [float(v) for v in msg.data[:5]])

            node.create_subscription(Float32MultiArray, "/policy_inference/timing", on_policy_timing, 50)
            self._String = String
            self._policy_pub = node.create_publisher(String, POLICY_COMMAND_TOPIC, 10)
            # target-colour command (bonus subtask): only published while the Target panel is on
            self._task_pub = node.create_publisher(String, target.topic, 10)
            self._Float32MultiArray = Float32MultiArray
            self._hand_pub = node.create_publisher(Float32MultiArray, f"/{SIDE}/hand/policy_output", 1)   # open hand only
            node.create_timer(0.2, self.publish_target)
            from rclpy.qos import QoSProfile, ReliabilityPolicy
            from sensor_msgs.msg import Image
            image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            for cam in CAMERAS:
                node.create_subscription(Image, f"/{cam}/color", on_image(cam), image_qos)
            try:   # station check: each camera's factory intrinsics (published once a second by the camera node)
                from ingress.msg import CameraIntrinsics

                def on_intrinsics(cam):
                    return lambda msg: stcheck.feed_intrinsics(cam, msg.fx, msg.fy, msg.cx, msg.cy)
                for cam in CAMERAS:
                    node.create_subscription(CameraIntrinsics, f"/{cam}/intrinsics", on_intrinsics(cam), 10)
            except Exception as exc:
                print(f"Camera intrinsics not available for the station check: {type(exc).__name__}: {exc}", flush=True)
            self._srv_types = {"Trigger": Trigger, "SetBool": SetBool}
            try:   # the controller's parameter services, for "Set standard values" (franka_config.py)
                from franka_msgs.srv import SetLoad, SetStiffnessFrame, SetTCPFrame
                for key, kind in (("tcp", SetTCPFrame), ("stiffness", SetStiffnessFrame), ("load", SetLoad)):
                    self._franka_clients[key] = node.create_client(kind, f"{FRANKA_PARAM_SERVICES}/{self.FRANKA_SERVICES[key]}")
            except Exception as exc:
                print(f"Franka parameter services not available: {type(exc).__name__}: {exc}", flush=True)
            for key, (name, kind) in self.SERVICES.items():
                self._clients[key] = node.create_client(self._srv_types[kind], name)
            node.create_timer(1.0, on_timer)
            self.ok = True
            try:
                rclpy.spin(node)
            except ExternalShutdownException:
                pass
        except Exception as exc:  # the page still works for start/stop without ROS
            self.error = f"{type(exc).__name__}: {exc}"
            self.ok = False

    # -- live data -------------------------------------------------------------
    def rates(self):
        """Per stream: messages per second over the last 2 s, the largest gap in that window (ms) and its age (s)."""
        now, out = time.time(), {}
        for name, times in list(self.stamps.items()):
            recent = [t for t in times if now - t < 2.0]
            if not times:
                continue
            gaps = [b - a for a, b in zip(recent, recent[1:])]
            out[name] = {"hz": round(len(recent) / 2.0, 1), "max_gap_ms": round(max(gaps) * 1000) if gaps else None, "age": round(now - times[-1], 1)}
        return out

    def live(self):
        now = time.time()

        def get(key, stream, limit=1.5):
            """Latest value stored under `key`, if its stream delivered a message recently."""
            times = self.stamps.get(stream)
            return self.tele.get(key) if times and now - times[-1] < limit else None

        policy = self.policy_running   # then show what the policy outputs as the command, also in preview
        return {
            "t": round(now, 2),
            "arm": get("arm", "arm_pose"),
            "arm_cmd": get("policy_arm", "policy_arm") if policy else get("arm_cmd", "arm_cmd", 1e9),   # the controller keeps holding the last target, so keep showing it
            "hand": get("hand", "hand"),
            "hand_cmd": get("policy_hand", "policy_hand") if policy else get("hand_cmd", "hand_cmd"),
            "policy": policy,
            "hand_current": get("hand_current", "hand_current"),
            "hand_temp": get("hand_temp", "hand_temp", 8.0),
            "franka": get("franka", "arm_state"),
        }

    def frame_bgr(self, cam, width=480, with_time=False):
        """Latest frame of a camera as a BGR image no wider than width, or None if there is no recent frame.
        with_time: (arrival time, image) instead."""
        import cv2
        import numpy as np

        item = self.frames.get(cam)   # read once: the camera callback replaces it
        if not item or time.time() - item[0] > 2.0:
            return None
        msg = item[1]
        if msg.encoding not in ("rgb8", "bgr8"):
            return None
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, : msg.width * 3].reshape(msg.height, msg.width, 3)
        if msg.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if img.shape[1] > width:
            img = cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)
        return (item[0], img) if with_time else img

    def jpeg(self, cam, width=960, draw=None):
        """Latest frame of a camera as JPEG bytes, or None if there is no recent frame. draw(image) may paint onto it."""
        import cv2
        import numpy as np

        item = self.frames.get(cam)
        if not item or time.time() - item[0] > 2.0:
            return None
        msg = item[1]
        channels = 3 if msg.encoding in ("rgb8", "bgr8") else 1
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.step)[:, : msg.width * channels]
        img = img.reshape(msg.height, msg.width, channels) if channels == 3 else img
        if msg.encoding == "rgb8":
            img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        if img.shape[1] > width:
            img = cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_AREA)
        if draw is not None:
            img = img.copy()   # the message's own pixels must stay as they are
            draw(img)
        img = rotate_for_display(cam, img)  # display only: the recorded data is not turned
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
        return buf.tobytes() if ok else None

    # -- control ---------------------------------------------------------------
    def ready(self, key):
        c = self._clients.get(key)
        return bool(c and c.service_is_ready())

    def call(self, key, data=None, timeout=5.0):
        """Call one of SERVICES and return (success, message). Raises ControlError if it cannot."""
        name, kind = self.SERVICES[key]
        cli = self._clients.get(key)
        if cli is None or not cli.service_is_ready():
            raise ControlError(f"{name} is not available. Is the launch running?")
        req = self._srv_types[kind].Request()
        if kind == "SetBool":
            req.data = bool(data)
        done = threading.Event()
        fut = cli.call_async(req)
        fut.add_done_callback(lambda f: done.set())
        if not done.wait(timeout):
            fut.cancel()
            raise ControlError(f"{name} did not answer within {timeout:.0f} s")
        res = fut.result()
        return bool(res.success), str(getattr(res, "message", ""))

    def controller_snapshot(self, timeout=3.0, budget=20.0):
        """The parameters of every node of the Franka controller (namespace /paco on the NUC), as they are right now:
        controller names, gains, limits, whatever those nodes declare. Stored with every evaluated run, so a changed
        controller setup can be found afterwards. Never raises; what could not be read is listed under "problems"."""
        out = {"read_at": time.strftime("%Y-%m-%d %H:%M:%S"), "nodes": {}, "problems": []}
        node = self._node
        if node is None:
            out["problems"].append("ROS is not available")
            return out
        try:
            from rcl_interfaces.srv import GetParameters, ListParameters
            from rcl_interfaces.msg import ParameterType as PT

            def ask(cli, req):
                if not cli.wait_for_service(timeout_sec=1.0):
                    return None
                done = threading.Event()
                fut = cli.call_async(req)
                fut.add_done_callback(lambda f: done.set())
                if not done.wait(timeout):
                    fut.cancel()
                    return None
                return fut.result()

            def value(v):
                return {PT.PARAMETER_BOOL: lambda: bool(v.bool_value), PT.PARAMETER_INTEGER: lambda: int(v.integer_value),
                        PT.PARAMETER_DOUBLE: lambda: float(v.double_value), PT.PARAMETER_STRING: lambda: str(v.string_value),
                        PT.PARAMETER_BOOL_ARRAY: lambda: [bool(x) for x in v.bool_array_value],
                        PT.PARAMETER_INTEGER_ARRAY: lambda: [int(x) for x in v.integer_array_value],
                        PT.PARAMETER_DOUBLE_ARRAY: lambda: [float(x) for x in v.double_array_value],
                        PT.PARAMETER_STRING_ARRAY: lambda: [str(x) for x in v.string_array_value]}.get(v.type, lambda: None)()

            names = sorted({(ns.rstrip("/") + "/" + name) for name, ns in node.get_node_names_and_namespaces()
                            if ns == f"/{NUC_HOST}" or ns.startswith(f"/{NUC_HOST}/")})
            if not names:
                out["problems"].append("no controller node found")
            t_end = time.time() + budget
            for full in names:
                if time.time() > t_end:
                    out["problems"].append(f"{full}: not read, time budget used up")
                    continue
                lc, gc = node.create_client(ListParameters, full + "/list_parameters"), node.create_client(GetParameters, full + "/get_parameters")
                try:
                    listed = ask(lc, ListParameters.Request())
                    if listed is None:
                        out["problems"].append(f"{full}: parameters not answered")
                        continue
                    keys = [k for k in listed.result.names if not k.startswith("qos_overrides")]
                    got = ask(gc, GetParameters.Request(names=keys)) if keys else None
                    if keys and got is None:
                        out["problems"].append(f"{full}: values not answered")
                        continue
                    out["nodes"][full] = {k: value(v) for k, v in zip(keys, got.values)} if keys else {}
                finally:
                    node.destroy_client(lc), node.destroy_client(gc)
        except Exception as exc:
            out["problems"].append(f"{type(exc).__name__}: {exc}")
        return out

    FRANKA_SERVICES = {"tcp": "set_tcp_frame", "stiffness": "set_stiffness_frame", "load": "set_load"}

    def franka_config(self):
        """The robot's end-effector settings against franka_standard.json (franka_config.py)."""
        fresh = bool(self.robot_stamp and time.time() - self.robot_stamp < 2.0)
        return franka_config.check(self.ee_params if fresh else None)

    def set_franka_standard(self, timeout=8.0):
        """Set the standard end-effector frame, stiffness frame and load through the controller. Returns what was set.
        The caller checks that nothing drives the arm: the reported hand pose jumps when the frame changes."""
        standard, now = franka_config.load_standard(), self.ee_params
        state = self.franka_config()
        if state["state"] != "bad" or standard is None or not now:
            raise ControlError(state.get("text") or "There is nothing to set.")
        todo = {d["where"] for d in state["differences"]} - {"desk"}
        if not todo:
            raise ControlError("The values that differ can only be set in Franka Desk: " + ", ".join(state["desk_only"]) + ".")
        done = []
        for key in ("tcp", "stiffness", "load"):
            if key not in todo:
                continue
            cli = self._franka_clients.get(key)
            if cli is None or not cli.service_is_ready():
                raise ControlError(f"The controller's {self.FRANKA_SERVICES[key]} service is not available. Is the controller running?")
            req = cli.srv_type.Request()
            try:
                if key == "tcp":
                    req.transformation = franka_config.tcp_frame(standard, now)
                elif key == "stiffness":
                    req.transformation = [float(v) for v in standard["ee_t_k"]]
                else:
                    req.mass, req.center_of_mass, req.load_inertia = float(standard["m_load"]), list(standard["f_x_cload"]), list(standard["i_load"])
            except ValueError as exc:
                raise ControlError(str(exc))
            finished = threading.Event()
            fut = cli.call_async(req)
            fut.add_done_callback(lambda f: finished.set())
            if not finished.wait(timeout):
                fut.cancel()
                raise ControlError(f"{self.FRANKA_SERVICES[key]} did not answer within {timeout:.0f} s.")
            res = fut.result()
            if not res.success:
                raise ControlError(f"The controller refused {self.FRANKA_SERVICES[key]}: {res.error or 'no reason given'}")
            done.append(self.FRANKA_SERVICES[key])
        return done

    def policy_command(self, text):
        """Send start, stop, reset or init_arm to the inference node (what `ros2 topic pub /model_inference_command` does)."""
        if self._policy_pub is None:
            raise ControlError("ROS is not available, so the policy cannot be commanded.")
        msg = self._String()
        msg.data = text
        self._policy_pub.publish(msg)

    def hand_command(self, values):
        """Send one hand pose (joint angles, rad) to the ORCA hand node, as the policy does. False without ROS."""
        if self._hand_pub is None:
            return False
        msg = self._Float32MultiArray()
        msg.data = [float(v) for v in values]
        self._hand_pub.publish(msg)
        return True

    def publish_target(self):
        """Publish the Target panel's command (5 times per second and after every change); nothing while it is off."""
        text = target.message()
        if text and self._task_pub is not None:
            msg = self._String()
            msg.data = text
            self._task_pub.publish(msg)

    def policy_timing(self, window=10.0, since=None):
        """How long the policy's steps took over the last `window` seconds, and since `since` (when the policy was started).
        None while no step was reported, e.g. with an inference node from before the timing topic existed."""
        return summarise_timing(self.timing, time.time(), window, since)

    def policy_listeners(self):
        """Nodes listening for policy commands: the inference node does once its policy is loaded."""
        return self._policy_pub.get_subscription_count() if self._policy_pub is not None else 0

    @property
    def policy_running(self):
        """True while the inference node produces actions (in preview they stay on /policy_inference)."""
        now = time.time()
        return len([t for t in self.stamps.get("policy_arm") or [] if now - t < 1.0]) >= 3

    @property
    def commands_flowing(self):
        """True while arm commands are really being sent (teleop running, or a smooth move)."""
        return len([t for t in self._cmd_times if time.time() - t < 0.5]) >= 3   # >= 6 Hz: the policy sends exactly 10 Hz, so a 10 Hz cut-off flickered

    @property
    def moving(self):
        return time.time() < self.move_until

    @property
    def teleop_running(self):
        """True while the glove drives the arm: commands flow and it is not one of our smooth moves."""
        return self.commands_flowing and not self.moving

    @property
    def hand_following(self):
        return len([t for t in self._hand_times if time.time() - t < 0.5]) >= 3   # >= 6 Hz, see commands_flowing

    def info(self):
        age = time.time() - self.robot_stamp if self.robot_stamp else None
        fresh = age is not None and age < 2.0
        return {
            "ros_ok": self.ok,
            "ros_error": self.error,
            "robot": self.robot if fresh else None,
            "robot_age": age,
            "checks": self.checks,
            "franka_config": self.franka_config(),
        }


def ros2_cmd(*args):
    """Use ros2 directly when the server runs inside the pixi env, else go through pixi."""
    if shutil.which("ros2"):
        return ["ros2", *args]
    return ["pixi", "run", "ros2", *args]


def external_launches(own_pids):
    """Launches of the same kind that were started outside this page (e.g. in a terminal)."""
    try:
        out = subprocess.run(["pgrep", "-af", r"ros2 launch experiments"], capture_output=True, text=True, timeout=3).stdout
    except Exception:
        return []
    found = []
    for line in out.splitlines():
        pid, _, cmd = line.partition(" ")
        if not pid.isdigit() or "pgrep" in cmd:
            continue
        pid = int(pid)
        try:
            sid = os.getsid(pid)
        except ProcessLookupError:
            continue
        if sid in own_pids or pid in own_pids:
            continue
        kind = "recording" if "record_demonstration" in cmd else "teleop" if "teleop_rokoko" in cmd else "inference" if "run_policy_inference" in cmd else "other"
        if kind not in found:
            found.append(kind)
    return found


class Operate:
    """What the keyboard runner did, as button actions. Recording state is tracked here
    because the logger node does not report it."""

    def __init__(self):
        self.rec = "idle"  # idle | recording | review | saving
        self.rec_starting = False
        self.rec_started = None
        self.rec_duration = None
        self.last_saved = None
        self.message = ""
        self.accurate = False
        self.torque = True
        self.dataset = None
        self.relax_after_start = False
        self.move_check = None
        self.hand_open_until = None   # while Move to center holds the hand open for the next policy run
        self._lock = threading.Lock()
        # where the arm goes after "Stop recording and pause": off | center | start | drop_<colour> | drop_label
        # (drop_label: the drop pose of the demo's Cube colour label, sent by the page with the stop)
        self.after_stop = "off"
        self.stop_tail = True     # "Keep recording after Stop" (on by default since 2026-12-01): the logger stops tail_len s after the press
        self.tail_len = STOP_TAIL_S
        self.stop_at = None       # while a tail runs: (time of the press, time the logger is stopped, colour label)
        self.stop_info = None     # of the stopped demo: when Stop was pressed and how long the logger ran on
        try:
            saved = json.loads(SETTINGS_FILE.read_text())
            value = saved.get("after_stop", "off")
            self.after_stop = value if value in AFTER_STOP else "off"
            self.stop_tail = bool(saved.get("stop_tail", True))
            tail = float(saved.get("stop_tail_s", STOP_TAIL_S))
            self.tail_len = tail if 0.5 <= tail <= 10.0 else STOP_TAIL_S
        except Exception:
            pass

    def set_after_stop(self, value):
        if value not in AFTER_STOP:
            raise ControlError("Choose off, center, start, a drop pose or the demo's colour.")
        if value == "start" and not self.start_pose()["saved"]:
            raise ControlError("No custom pose is saved yet. Set one first.")
        self.after_stop = value
        update_settings(SETTINGS_FILE, after_stop=value)   # merged: the Target panel keeps its settings there too
        return ""

    def set_stop_tail(self, on):
        if self.stop_at:
            raise ControlError("A recording is stopping right now. Change it afterwards.")
        self.stop_tail = bool(on)
        update_settings(SETTINGS_FILE, stop_tail=self.stop_tail)
        return ""

    def reset(self, dataset=None):
        self.rec, self.rec_started, self.rec_duration = "idle", None, None
        self.message, self.accurate, self.torque, self.dataset = "", False, True, dataset
        self.relax_after_start = True   # switch the hand torque off once the hand node is up
        self.move_check = None          # (time when a smooth move ends, what it was)
        self.stop_at, self.stop_info = None, None

    def _torque(self, on):
        """Hand torque on/off if the hand node is there. Returns a note on failure, never raises."""
        if not monitor.ready("hand_torque"):
            return ""
        try:
            ok, msg = monitor.call("hand_torque", on)
            if ok:
                self.torque = bool(on)
                return ""
            return f"Hand torque could not be switched {'on' if on else 'off'}: {msg}"
        except ControlError as exc:
            return str(exc)

    def supervise(self):
        """Background loop: keeps the hand relaxed whenever it is neither teleoperated nor moving to a pose."""
        import math

        while True:
            time.sleep(0.3)
            try:
                if monitor is None:
                    continue
                if getattr(self, "relax_after_start", False) and monitor.ready("hand_torque"):
                    time.sleep(1.5)  # the hand node has just finished moving to its neutral pose
                    self.relax_after_start = False
                    if not monitor.commands_flowing and not monitor.hand_following:
                        self._torque(False)
                hold = getattr(self, "hand_open_until", None)
                if hold and (inference.policy_on or time.time() > hold or not inference.running):
                    self.hand_open_until = None   # the policy took over, or nobody started it: relax as before
                    if not inference.policy_on and not monitor.teleop_running and not monitor.hand_following:
                        self._torque(False)
                check = getattr(self, "move_check", None)
                if check and time.time() > check[0] + 3.0:   # the move is over and the arm has settled
                    self.move_check = None
                    if not monitor.teleop_running and not monitor.hand_following and not getattr(self, "hand_open_until", None):
                        self._torque(False)
                    arm, goal = monitor.tele.get("arm"), check[2]   # the true goal, not the (corrected) command
                    if arm and goal:
                        dot = abs(sum(a * b for a, b in zip(arm[3:], goal)))
                        off = math.degrees(2 * math.acos(min(1.0, dot)))
                        if off > 6.0:
                            near = self.joints_near_limit(25.0)
                            if near:
                                why = ("A joint close to its limit can block the turn: " + ", ".join(f"joint {j} ({max(m, 0):.0f}° left)" for j, m in near)
                                       + ". Untwist the arm (see Arm details) and move there again.")
                            else:
                                why = ("No joint is near its limit, so the arm is not blocked. The controller holds the hand's orientation only softly, "
                                       "and joint friction can leave it a few degrees short; which way depends on where the arm came from. "
                                       "Arm details shows commanded against measured.")
                            self.message = f"The arm reached the {check[1]} position, but its hand orientation is {off:.0f}° away from the target. {why}"
            except Exception:
                pass

    @staticmethod
    def joints_near_limit(margin_deg):
        import math

        fr = monitor.tele.get("franka") if monitor else None
        if not fr or not monitor.stamps.get("arm_state") or time.time() - monitor.stamps["arm_state"][-1] > 2.0:
            return []
        out = []
        for i, (q, (lo, hi)) in enumerate(zip(fr["q"], JOINT_LIMITS)):
            m = math.degrees(min(q - lo, hi - q))
            if m < margin_deg:
                out.append((i + 1, m))
        return out

    # teleop ---------------------------------------------------------------
    def teleop_start(self, record=False):
        if inference.running:
            raise ControlError("A policy launch is running. In teleop recovery mode use Take over; otherwise stop the policy launch first.")
        if record and self.rec != "idle":
            raise ControlError("Save or discard the previous demo first." if self.rec == "review" else f"The logger is {self.rec}.")
        if record and not monitor.ready("rec_start"):
            raise ControlError("The logger is not running, so nothing can be recorded.")
        if record:
            try:
                target.check_can_record()
            except TargetError as exc:
                raise ControlError(str(exc))
            _station_guard("recording")
        if monitor.moving:
            raise ControlError("The arm is still moving to a pose. Wait, or stop the move first.")
        if mover.running and not (teleop.running or recording.running):
            raise ControlError("Start the station launch first (section 2). Only the arm mover for Move to center is running.")
        robot = monitor.info()["robot"]
        notes = []
        if monitor.ready("resume") and not robot:
            raise ControlError("The Franka controller is not running. Start it first. (To test only the hand, use the Hand follows glove switch.)")
        if robot and robot["mode"] != "ready":
            raise ControlError(f"The robot is not ready ({robot['mode'].replace('_', ' ')}). Restart the controller first.")
        if not monitor.ready("resume") and not monitor.ready("hand_follow"):
            raise ControlError("Neither arm teleop nor hand tracking is available. Start the launch first.")
        self.relax_after_start = False
        self.hand_open_until = None   # teleop drives the hand now
        note = self._torque(True)   # the hand is only powered while teleop runs or the arm moves to a pose
        if note:
            notes.append(note)
        if record:
            # Recording must begin AT the start pose, without the fingers' power-on snap in it:
            # let the fingers reach the glove pose first, then start the arm and the recording together.
            if monitor.ready("hand_follow"):
                monitor.call("hand_follow", True)
                time.sleep(HAND_SETTLE_S)
            else:
                notes.append("Hand tracking is not available.")
            if monitor.ready("resume"):
                ok, _ = monitor.call("resume")
                if not ok:
                    self.teleop_pause()
                    raise ControlError("Arm teleop did not start: the teleop node has no robot pose or no glove data yet.")
            else:
                notes.append("Arm teleop is not running in this launch.")
            try:
                self.rec_start()
            except ControlError as exc:
                notes.append(f"Teleop is running, but the recording did not start: {exc}")
            return " ".join(notes)
        if monitor.ready("resume"):
            ok, _ = monitor.call("resume")
            if not ok:
                self._torque(False)
                raise ControlError("Arm teleop did not start: the teleop node has no robot pose or no glove data yet.")
        else:
            if not hand_only_launch():   # there it is the point, not a problem
                notes.append("Arm teleop is not running in this launch.")
        if monitor.ready("hand_follow"):
            monitor.call("hand_follow", True)
        else:
            notes.append("Hand tracking is not available.")
        return " ".join(notes)

    def teleop_pause(self, relax=True):
        monitor.move_until = 0.0
        errors = []
        for key, arg in (("pause", None), ("hand_follow", False)):
            if monitor.ready(key):
                try:
                    monitor.call(key, arg)
                except ControlError as exc:
                    errors.append(str(exc))
        note = self._torque(False) if relax else ""   # relax the hand while paused, so its motors can cool down
        if note:
            errors.append(note)
        if errors:
            raise ControlError(" ".join(errors))
        return ""

    def _move(self, key, what, target, goal_quat=None):
        if inference.running and (inference.policy_on or inference.init == "moving"):
            raise ControlError("The policy drives the arm. Stop the policy first.")
        if monitor.moving:   # by the clock, so it holds before the first targets have arrived here
            raise ControlError("A move is already running.")
        if monitor.commands_flowing:
            raise ControlError("A move is already running." if monitor.moving else "Pause teleop first.")
        ready, why = _robot_ready(listening=False)
        if not ready:
            raise ControlError(why)
        dist = self._distance(target)
        if dist is None:
            raise ControlError("The arm position is unknown.")
        if dist > MAX_MOVE_M:
            raise ControlError(f"The {what} is {dist * 100:.0f} cm away, more than the {MAX_MOVE_M * 100:.0f} cm limit. Bring the arm closer first.")
        started = _ensure_mover(key)
        self.relax_after_start = False
        self.hand_open_until = None
        self._torque(True)   # keep the fingers from flopping while the arm moves
        ok, msg = monitor.call(key)
        end = time.time() + 5.0
        while not ok and started and time.time() < end:   # a fresh mover needs a moment to read the arm pose
            time.sleep(0.3)
            ok, msg = monitor.call(key)
        if not ok:
            self._torque(False)
            raise ControlError(msg or "The teleop node refused: it has no robot pose yet, or teleop is running.")
        try:
            duration = float(msg)
        except ValueError:
            duration = dist / 0.10 + 1.0
        monitor.move_until, monitor.move_what = time.time() + duration + 0.4, what
        self.move_check = (monitor.move_until, what, goal_quat)
        self.message = ""
        return f"The arm is moving to the {what} ({duration:.0f} s)."

    def move2init(self):
        sp = self.start_pose()
        if not sp["saved"]:
            raise ControlError("No custom pose is saved for this station yet. Bring the arm to the pose you want and press Set.")
        return self._move("move2init", "custom pose", sp["position"], sp.get("quat"))

    def center_pose(self):
        """The center pose as [x, y, z, qx, qy, qz, qw] in the world frame, as the teleop node builds it for move2center."""
        from scipy.spatial.transform import Rotation

        # the node's center orientation: palm straight down (180 deg about x), then the turn about the vertical axis
        goal = Rotation.from_euler("z", self.center_yaw(), degrees=True) * Rotation.from_euler("x", 180, degrees=True)
        return [float(v) for v in CENTER_POS] + [float(v) for v in goal.as_quat()]

    def move2center(self):
        note = self._move("move2center", "center pose", CENTER_POS, self.center_pose()[3:])
        return note + self.open_hand(monitor.move_until)

    def open_hand(self, until):
        """Open the hand while the arm moves (until `until`, at least 1.5 s) and, if a live policy launch is up, keep it
        powered and open until Start policy or HAND_OPEN_HOLD_S. Returns a note for the page ("" when nothing to say)."""
        pose = hand_open_pose()
        if pose is None or not monitor.ready("hand_torque"):
            return ""   # no pose configured, or no hand node running: the move goes on as before
        self._torque(True)
        end = max(until, time.time() + 1.5)
        # Demo mode: no hold. The hand motors are on only while the arm moves to a pose or a policy runs (person's
        # decision 2026-12-06), so the hand opens during the move and relaxes about 3 s after the arm has settled.
        if inference.running and not inference.preview and not demo.on:
            self.hand_open_until = end + HAND_OPEN_HOLD_S

        def send():
            while time.time() < end and not inference.policy_on:
                monitor.hand_command(pose)
                time.sleep(0.1)
        threading.Thread(target=send, daemon=True).start()
        return " The hand opens" + (f" and stays open until Start policy (at most {HAND_OPEN_HOLD_S / 60:.0f} min)." if getattr(self, "hand_open_until", None) else ".")

    def move2drop(self, colour):
        """Smooth move to the drop pose of one cube colour: hand horizontal, turned to the mean release heading."""
        if colour not in DROP_POS:
            raise ControlError("Choose red, blue or yellow.")
        return self._move(f"move2drop_{colour}", f"{colour} drop pose", DROP_POS[colour], self.drop_quat(colour))

    @staticmethod
    def drop_quat(colour):
        """[qx, qy, qz, qw] of a drop pose, as the teleop node builds it: palm down, then DROP_YAW_DEG about the vertical."""
        from scipy.spatial.transform import Rotation

        goal = Rotation.from_euler("z", DROP_YAW_DEG[colour], degrees=True) * Rotation.from_euler("x", 180, degrees=True)
        return [float(v) for v in goal.as_quat()]

    @staticmethod
    def center_yaw():
        import json

        try:
            yaw = float(json.loads(CENTER_ADJUST_FILE.read_text()).get("yaw_deg", 0.0))
            return yaw if abs(yaw) <= 45.0 else 0.0   # the node ignores values outside +-45 (nan fails this test too)
        except Exception:
            return 0.0

    def set_center_yaw(self, value):
        import json

        try:
            yaw = float(value)
        except (TypeError, ValueError):
            raise ControlError("Enter the correction as a number of degrees.")
        if not -45.0 <= yaw <= 45.0:
            raise ControlError("The correction must be between -45 and 45 degrees.")
        CENTER_ADJUST_FILE.parent.mkdir(parents=True, exist_ok=True)
        CENTER_ADJUST_FILE.write_text(json.dumps({"yaw_deg": yaw}, indent=2))
        return f"Center pose rotation correction set to {yaw:g} degrees. It applies at the next Move to center."

    @staticmethod
    def coil_yaw():
        """Yaw correction of the glove directions in degrees, as the teleop node will read it at the next resume."""
        try:
            yaw = float(json.loads(COIL_ADJUST_FILE.read_text()).get("yaw_deg", 0.0))
            return yaw if abs(yaw) <= 180.0 else 0.0   # the node ignores values outside +-180 (nan fails this test too)
        except Exception:
            return 0.0

    def set_coil_reverse(self, on):
        if monitor and monitor.teleop_running:
            raise ControlError("Pause teleop before changing the arm directions.")
        if self.rec != "idle":
            raise ControlError("Save or discard the current demo before changing the arm directions.")
        COIL_ADJUST_FILE.parent.mkdir(parents=True, exist_ok=True)
        COIL_ADJUST_FILE.write_text(json.dumps({"yaw_deg": 180.0 if on else 0.0}, indent=2))
        if on:
            return "Arm directions reversed: sideways and forward/back swap sides from the next Start teleop. Make the first moves small."
        return "Arm directions back to normal from the next Start teleop."

    def move_stop(self):
        """Stop a smooth move: pausing makes the node hold the last target."""
        monitor.call("pause")
        monitor.move_until = 0.0
        self.move_check = None
        self._torque(False)
        return "Move stopped."

    @staticmethod
    def _distance(target):
        import math

        if monitor and monitor.arm_pos and time.time() - monitor.arm_stamp < 2.0:
            return round(math.dist(target, monitor.arm_pos), 3)
        return None

    def set_start(self):
        if monitor.teleop_running:
            raise ControlError("Pause teleop first.")
        ok, msg = monitor.call("set_start")
        if not ok:
            raise ControlError(msg or "The teleop node refused.")
        return "Custom pose saved: the arm's current pose."

    def start_pose(self):
        """Saved start pose and its distance from the arm's current position."""
        import json
        import math

        out = {"saved": False, "position": None, "distance": None}
        try:
            data = json.loads(START_POSE_FILE.read_text())
            pos = [float(v) for v in data["position"]]
            out.update(saved=True, position=[round(v, 3) for v in pos], quat=[float(v) for v in data.get("quat_xyzw", [])] or None)
        except Exception:
            return out
        out["distance"] = self._distance(pos)
        return out

    def set_accurate(self, on):
        if monitor.teleop_running:
            raise ControlError("Pause teleop before changing the motion scale.")
        ok, msg = monitor.call("accurate", on)
        if not ok:
            raise ControlError(msg or "The teleop node refused.")
        self.accurate = bool(on)
        return f"Arm motion scale: {msg}"

    def set_torque(self, on):
        ok, msg = monitor.call("hand_torque", on)
        if not ok:
            raise ControlError(msg or "The hand node refused.")
        self.torque = bool(on)
        return ""

    # recording --------------------------------------------------------------
    def rec_start(self, takeover=False):
        if recovery.active and not takeover:
            raise ControlError("Teleop recovery mode: recordings start with Take over.")
        _station_guard("recording")
        with self._lock:
            if self.rec != "idle":
                raise ControlError("Save or discard the previous demo first." if self.rec == "review" else f"The logger is {self.rec}.")
            try:
                target.check_can_record()
            except TargetError as exc:
                raise ControlError(str(exc))
            self.rec_starting = True   # background encoding holds from here, before the logger starts
            try:
                if os.environ.get("APE_ENCODE_WHILE_RECORDING") == "0":   # the old hold; off by default since 2026-12-03
                    bg.suspend_now()
                ok, _ = monitor.call("rec_start")
                if not ok:
                    raise ControlError("The logger refused to start (it may still be saving).")
                self.rec, self.rec_started, self.rec_duration, self.message = "recording", time.time(), None, ""
                target.recording_started(self.rec_started)
                guide.recording_started(self.rec_started)
            finally:
                self.rec_starting = False
        return ""

    def rec_stop(self, colour=None, now=False):
        """Stop button while recording. With "Keep recording after Stop" on, the recording and teleop go on for
        tail_len seconds and then stop by themselves (the tail gives the last moves before the press their future action
        targets; manifest.csv and the .meta.json record its length); a second press, or now=True, stops at once. colour: the page's Cube colour label, for
        the after-stop choice drop_label."""
        with self._lock:
            if self.rec != "recording":
                raise ControlError("No recording is running.")
            pressed = time.time()
            if self.stop_at:                       # second press during the tail: stop now
                pressed, colour, now = self.stop_at[0], self.stop_at[2], True
            elif self.stop_tail and not now:
                self.stop_at = (pressed, pressed + self.tail_len, colour)
                threading.Thread(target=self._stop_after_tail, args=(self.stop_at,), daemon=True).start()
                return f"Recording goes on for {self.tail_len:g} s: keep moving naturally. Press again to stop now."
        return self._finish_stop(pressed, colour)

    def _stop_after_tail(self, pending):
        time.sleep(max(0.0, pending[1] - time.time()))
        with self._lock:
            if self.stop_at is not pending or self.rec != "recording":
                return                             # stopped by a second press, or the launch went away
        note = self._finish_stop(pending[0], pending[2], pending=pending)
        if note:
            self.message = note

    def _finish_stop(self, pressed, colour, pending=None):
        """Stop the logger, then pause teleop (the keyboard runner's order) and start the after-stop move."""
        with self._lock:
            if self.rec != "recording" or (pending is not None and self.stop_at is not pending):
                return ""
            self.stop_at = None
            ok, _ = monitor.call("rec_stop")
            stopped = time.time()
            self.rec_duration = stopped - self.rec_started
            # tail_s: how long the logger ran after the press (0 without a tail); kept in datasets unless build --cut-tail
            self.stop_info = {"stop_pressed_at_s": round(pressed - self.rec_started, 2),
                              "tail_s": round(max(0.0, stopped - pressed), 2) if stopped - pressed > 0.2 else 0.0}
            target.recording_stopped()
            guide.recording_stopped()
            self.rec = "review" if ok else "idle"
        note = "" if ok else "The logger reported no active recording."
        in_recovery = recovery.active
        go = self.after_stop if self.after_stop != "off" and not in_recovery else None   # recovery: the policy goes on from here
        if go == "drop_label":
            label = str(colour or "").strip().lower()
            go = f"drop_{label}" if label in DROP_POS else None
            if go is None:
                note = (note + f" The arm stays: the Cube colour label is {label or 'not set'}, so there is no drop pose to go to.").strip()
        try:
            # when the arm returns to a pose right away, keep the fingers powered through the move
            self.teleop_pause(relax=go is None and not in_recovery)
        except ControlError as exc:
            note = (note + " " + str(exc)).strip()
        if go:
            threading.Thread(target=self._return_after_stop, args=(go,), daemon=True).start()
        return note

    def rec_stop_no_return(self):
        """Stop the recording and pause teleop at once, without a tail or the automatic return move (used before a
        controller restart)."""
        keep, self.after_stop = self.after_stop, "off"
        try:
            return self.rec_stop(now=True)
        finally:
            self.after_stop = keep

    def _return_after_stop(self, where):
        """After a recording: move the arm to the chosen pose once teleop commands have stopped."""
        end = time.time() + 3.0
        while time.time() < end and monitor.commands_flowing:
            time.sleep(0.1)
        try:
            if where == "center":
                self.move2center()
            elif where == "start":
                self.move2init()
            else:
                self.move2drop(where[len("drop_"):])
        except ControlError as exc:
            self._torque(False)
            what = {"center": "center pose", "start": "custom pose"}.get(where, where[len("drop_"):] + " drop pose")
            self.message = f"The arm did not return to the {what}: {exc}"

    def rec_discard(self):
        with self._lock:
            if self.rec != "review":
                raise ControlError("There is no stopped demo to discard.")
            self.rec, self.message, self.stop_info = "idle", "Demo discarded.", None
        target.demo_finished()
        guide.demo_discarded()
        bg.wake()
        return ""

    def rec_save(self, labels=None, recovery=None):
        """recovery: (manifest columns, .meta.json entry) of a recovery demo (recovery.py), or None."""
        with self._lock:
            if self.rec != "review":
                raise ControlError("There is no stopped demo to save.")
            self.rec, self.message = "saving", ""
            stop = self.stop_info or {}

        def work():
            try:
                ok, _ = monitor.call("rec_save", timeout=1800)
                if ok:
                    files = self.files()
                    self.last_saved = files[-1]["name"] if files else None
                    self.message = f"Saved {self.last_saved}." if self.last_saved else "Saved."
                    tail = stop.get("tail_s") or 0.0
                    problem = station.register(self.dataset, labels or {}, tail_s=tail, tail_file=self.last_saved,
                                               columns=recovery[0] if recovery else None)
                    if self.last_saved:
                        extra = {
                            "arm_motion_scale": "accurate" if self.accurate else "normal",
                            "glove_direction_yaw_deg": self.coil_yaw(),
                            "end_effector_parameters": getattr(monitor, "ee_params", None),
                            # when Stop was pressed (s into the recording) and how long it went on after (the tail)
                            "stop": {**stop, "keep_recording_after_stop": tail > 0},
                        }
                        if target.meta() is not None:
                            extra["task_command"] = target.meta()   # the Target panel's changes during this demo
                        extra["station_check"] = stcheck.meta()   # config files, cameras, controller, code (station_check.py)
                        if recovery:
                            extra["recovery"] = recovery[1]   # taken over from a policy: run, interrupted evaluation, failure, timing
                        if camwatch is not None and self.rec_started:
                            # side camera position while this demo was recorded (camera_shift.py), against s04
                            extra["side_camera"] = camwatch.window(self.rec_started, self.rec_started + (self.rec_duration or 0.0))
                        placed = guide.demo_saved(self.dataset, self.last_saved)
                        if placed is not None:
                            extra["placement"] = placed   # the placement guide: where the cube lay, and the target
                        problem = " ".join(p for p in (problem, station.write_meta(self.dataset, self.last_saved, labels or {}, extra)) if p)
                    if self.last_saved:
                        # a live archive is complete once its .meta.json is in it; only then may it be copied
                        arc, stem = station.data / "archive" / self.dataset, Path(self.last_saved).stem
                        if live_archive.finalize(arc, stem, RAW / self.dataset) is not None:
                            record_archive(station.archive_status / self.dataset, arc, RAW / self.dataset, stem)   # listed as archived at once
                    if problem:
                        self.message += " " + problem
                    bg.wake()   # encode it now
                else:
                    self.message = "The logger could not save: no recording found."
            except ControlError as exc:
                self.message = f"Saving failed: {exc}"
            self.rec, self.stop_info = "idle", None
            target.demo_finished()
            guide.demo_discarded()   # nothing left over if the save failed

        threading.Thread(target=work, daemon=True).start()
        return ""

    def files(self):
        if not self.dataset:
            return []
        folder = RAW / self.dataset
        out = [{"name": f.name, "gb": round(f.stat().st_size / 1e9, 2)} for f in sorted(folder.glob("*.h5"))] if folder.is_dir() else []
        # demos recorded with live_archive have no raw .h5, only their archive (pending until finalize)
        arc = station.data / "archive" / self.dataset
        known = {f["name"] for f in out}
        for stem in live_archive.pending_stems(arc) + live_archive.live_stems(arc):
            if f"{stem}.h5" not in known:
                size = sum(f.stat().st_size for f in arc.glob(f"{stem}.*") if f.is_file())
                out.append({"name": f"{stem}.h5", "gb": round(size / 1e9, 2), "live_archive": True})
                known.add(f"{stem}.h5")
        return sorted(out, key=lambda f: f["name"])

    def info(self):
        files = self.files()
        logger = monitor.ready("rec_start") if monitor else False
        if not logger and self.rec in ("recording", "review"):
            self.rec, self.message, self.stop_at = "idle", "The recording launch stopped; the unsaved demo is lost.", None
            target.recording_stopped()
            target.demo_finished()
            guide.recording_stopped()
            guide.demo_discarded()
        policy = bool(monitor and monitor.policy_running)
        return {
            # a live policy also sends arm commands: that is not teleop
            "teleop_running": bool(monitor and monitor.teleop_running and not policy and not inference.running),
            "policy_running": policy,
            "hand_following": monitor.hand_following if monitor else False,
            "rec": self.rec,
            "rec_elapsed": (time.time() - self.rec_started) if self.rec == "recording" else self.rec_duration,
            "stop_tail": self.stop_tail,
            "tail_len": self.tail_len,
            "stopping_in": max(0.0, self.stop_at[1] - time.time()) if self.stop_at and self.rec == "recording" else None,
            "tail_s": (self.stop_info or {}).get("tail_s") if self.rec in ("review", "saving") else None,
            "dataset": self.dataset,
            "demo_count": len(files),
            "last_files": files[-3:],
            "last_saved": self.last_saved,
            "message": self.message,
            "accurate": self.accurate,
            "coil_yaw_deg": self.coil_yaw(),
            "torque": self.torque,
            "after_stop": self.after_stop,
            "start_pose": self.start_pose(),
            "center": {"position": list(CENTER_POS), "distance": self._distance(CENTER_POS), "yaw_deg": self.center_yaw()},
            "drops": {c: {"position": [round(v, 3) for v in pos], "yaw_deg": DROP_YAW_DEG[c], "distance": self._distance(pos)} for c, pos in DROP_POS.items()},
            "max_move": MAX_MOVE_M,
            "near_limit": [{"joint": j, "margin": round(m, 1)} for j, m in self.joints_near_limit(12.0)],
            "moving": monitor.move_what if monitor and monitor.moving else "",
            "move_left": max(0.0, monitor.move_until - time.time()) if monitor else 0.0,
            "target": {**target.info(), "tracker": tracker.info()},
        }


class CubeTracker:
    """Cube tracker of the Target panel: feeds place_detect.PlaceDetector with the wrist camera and the hand command
    about 10 times per second while the panel is on, and tells the Target panel when the target cube was placed
    (Auto next). A thread of its own; an image costs a few milliseconds."""

    CAM = "oakd_wrist_view"

    def __init__(self):
        self.det, self.fresh, self.error, self._seen = PlaceDetector(), False, "", 0.0

    def run(self):
        while True:
            time.sleep(0.1)
            try:
                self.step(time.time())
            except Exception as exc:   # never ends the thread; the panel shows that the tracker is not working
                self.error, self.fresh = f"{type(exc).__name__}: {exc}", False
                time.sleep(1.0)

    def step(self, now):
        if monitor is None or not target.enabled:
            if self.det.closed is not None:
                self.det = PlaceDetector()   # panel off: start clean next time
            self.fresh = False
            return None
        hand_times = monitor.stamps.get("hand_cmd")
        hand = monitor.tele.get("hand_cmd") if hand_times and now - hand_times[-1] < 1.0 else None
        stamp, msg = monitor.frames.get(self.CAM) or (0.0, None)
        image = None
        if msg is not None and now - stamp < 0.5 and stamp != self._seen:
            self._seen = stamp
            image = self.bgr(msg)
        self.fresh = hand is not None and now - self._seen < 1.0
        if hand is None:
            return None
        event = self.det.step(now, hand_flex(hand), image, target.message())
        if event is not None:
            event["fresh"] = self.fresh
            # a "placed" seen without a current wrist image is not trusted
            event["switched"] = bool(event["kind"] == "placed" and self.fresh and target.placed())
        self.error = ""
        return event

    @staticmethod
    def bgr(msg):
        import cv2
        import numpy as np

        if msg.encoding not in ("rgb8", "bgr8"):
            return None
        w, h = int(msg.width), int(msg.height)
        img = np.frombuffer(msg.data, np.uint8)
        img = (img.reshape(h, int(msg.step))[:, : w * 3] if int(msg.step) != w * 3 else img).reshape(h, w, 3)
        img = cv2.resize(img, PLACE_SIZE, interpolation=cv2.INTER_AREA)   # small first: the detector works at this size
        return cv2.cvtColor(img, cv2.COLOR_RGB2BGR) if msg.encoding == "rgb8" else img

    def info(self):
        return {**self.det.info(time.time()), "fresh": self.fresh, "error": self.error}


tracker = CubeTracker()
operate = Operate()
target = Target(SETTINGS_FILE)   # Target panel: the target-colour command of the bonus subtask
target.on_change = lambda: monitor and monitor.publish_target()


def _floor_cm():
    """The wooden floor's size from station.json ("arena_floor_cm": [white-to-red, blue-to-yellow]), else the estimate."""
    try:
        v = json.loads(STATION_FILE.read_text()).get("arena_floor_cm")
        return (float(v[0]), float(v[1])) if v and len(v) == 2 and 10 < float(v[0]) < 100 and 10 < float(v[1]) < 100 else None
    except Exception:
        return None


guide = Guide(SETTINGS_FILE, DATA, floor=_floor_cm())   # placement guide: where to put the cube, coverage map

try:   # station check, side camera: where the robot base plate is in the workspace image (camera_shift.py)
    camwatch = camera_shift.CameraWatch(camera_shift.CameraShift())
except Exception as exc:
    camwatch = None
    print(f"Side camera check is off: {type(exc).__name__}: {exc}", flush=True)


# station check: config files (confirm), cameras, controller parameters, code state (station_check.py)
stcheck = station_check.StationCheck(
    {"retargeter_cfgs": WORKSPACE / "install/experiments/share/experiments/cfgs/retargeter/retargeter_cfgs_orcahand_v2.yaml",
     "mano_adjustment": WORKSPACE / "install/experiments/share/experiments/cfgs/retargeter/mano_adjustment_orcahand_v2.yaml",
     "hand_config": station.hand_cfg_dir / "config.yaml",
     "hand_calibration": station.hand_cfg_dir / "calibration.yaml"},
    station_check.Confirmations(DATA / "station_check_confirmed.json", DATA / "station_check_log.csv"),
    references=station_check.References(DATA / "station_reference"))


def camera_watch():
    """Background loop: measures the side camera's position every 3 s while its image arrives (about 15 ms each),
    and gives the station check the camera frame rates."""
    while True:
        time.sleep(3.0)
        try:
            if monitor is None:
                continue
            rates = monitor.rates()
            for cam in CAMERAS:
                r = rates.get(cam)
                if r and r["age"] < 2.0:
                    stcheck.feed_rate(cam, r["hz"])
            if camwatch is None:
                continue
            img = monitor.frame_bgr(CAMERAS[0], width=960)
            if img is not None:
                camwatch.observe(img)
        except Exception as exc:
            if camwatch is not None:
                camwatch.error = f"{type(exc).__name__}: {exc}"


def _local_changes(repo):
    """Tracked files with uncommitted changes in a checkout (handoff notes left out), or [] if it cannot be read."""
    try:
        out = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
                             capture_output=True, text=True, timeout=10).stdout
        return [line[3:] for line in out.splitlines() if line[3:] and not line[3:].startswith("handoff/")]
    except Exception:
        return []


def station_watch():
    """Background loop: code state every minute; the Franka controller's parameters every 10 minutes while the
    controller runs and nothing is recorded (reading them takes a few seconds)."""
    last_ctrl = 0.0
    while True:
        try:
            stcheck.feed_code({"rwr_system": _local_changes(HERE), "rwr_il": _local_changes(station.tool.parent.parent)})
            if (monitor is not None and time.time() - last_ctrl > 600 and operate.rec == "idle"
                    and monitor.info().get("robot")):
                last_ctrl = time.time()
                stcheck.feed_controller(monitor.controller_snapshot())
        except Exception as exc:
            print(f"Station check: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(60.0)


def station_items():
    """What the station check reports now, for the box at the top of the page: [{key, level, title, detail}].
    level warn = shown until it goes away; block = must be confirmed in the page before recording or a policy start."""
    items = []
    cam = camwatch.status() if camwatch else None
    if cam and cam["state"] == "outside":
        known = "; ".join(f"{k['name']} dx {k['dx']:+.1f}, dy {k['dy']:+.1f}" for k in cam["known_positions"])
        items.append({"key": "side_camera", "level": "warn", "title": "Side camera moved",
                      "detail": (f"The workspace image is shifted by dx {cam['dx']:+.1f}, dy {cam['dy']:+.1f} px against the reference "
                                 f"({cam['reference'].split(' (')[0]}), measured on the robot's base plate: {cam['distance_px']:.1f} px from "
                                 f"the nearest position the training data was recorded at ({known}; warning above {cam['warn_px']:g} px). "
                                 "The camera was probably moved by someone between sessions; demos and policy runs now see the arena "
                                 "from a position the training data does not have. Do not move it back by hand without telling the team.")})
    return items + stcheck.items()


switch_view = colour_switch.Watch()   # colour switch: what the workspace camera shows now, for the policy card


def switch_watch():
    """Background loop: while a colour-switch launch waits for Start policy, look at the workspace camera twice a second, so
    the policy card can show which policy would start. The decision at Start policy is made afresh (_switch_decide)."""
    while True:
        time.sleep(0.5)
        try:
            if monitor is None or not (inference.running and inference.spec) or inference.policy_on:
                switch_view.clear()
                continue
            img = monitor.frame_bgr(CAMERAS[0])
            if img is not None:
                switch_view.observe(img)
        except Exception:
            switch_view.clear()


def _switch_decide():
    """Colour switch at Start policy: decide the cube colour from the workspace camera images that arrive from now on
    (0.5 s, up to 1 s if unclear) and say which policy to start. A colour with its own specialist: that one. A colour
    without one, unclear, or no camera: the all-colour policy."""
    decision = colour_switch.collect(lambda: monitor.frame_bgr(CAMERAS[0], with_time=True) if monitor else None,
                                     specialists=tuple(inference.spec))
    decision.update(**{c: {"run": r, "ckpt": k} for c, (r, k) in inference.spec.items()},
                    other={"run": inference.run, "ckpt": inference.ckpt}, decided_at=time.strftime("%Y-%m-%d %H:%M:%S"))
    return decision


def placement_watch():
    """Background loop: the placement guide looks at the workspace camera about three times per second while it is on."""
    while True:
        time.sleep(0.3)
        try:
            if guide.mode == "off" or monitor is None:
                continue
            img = monitor.frame_bgr(CAMERAS[0])
            if img is not None:
                guide.observe(img)
        except Exception as exc:
            guide.message = f"Placement guide error: {type(exc).__name__}: {exc}"
nuc = NucSession()
teleop = PtyProcess("teleop")
recording = PtyProcess("recording")
job = PtyProcess("job")  # transfer and clear of recorded demos, evaluation upload
# Processing and uploads run at the lowest CPU priority (inherited by every child), so they can run during a
# recording: teleop, cameras and the logger always get the CPU first. ionice is not used: the NVMe disk has no
# I/O scheduler ("none"), so it would do nothing. Uploads go out over wifi/VPN, not the robot's wired link.
BACKGROUND = ["nice", "-n", "19"]
job.dataset = None
class GraspGuard:
    """Failed-grasp check (grasp_watch.py, since 2026-12-07; off unless the launch was started with it). APE only reads:
    the policy's hand output and the thumb motor's current. After the chosen number of failed grasps in a row it does
    what a person would do in the page: Stop policy, Move to center (the Operate card's smooth move, hand open), Start
    policy again with the same policy. While that goes on (`busy`) the evaluated run and the Demo day run are kept
    going, as one run. A Stop from the page or the end of the launch ends it without a new start."""

    CURRENT_MAX_AGE_S = 0.5

    def __init__(self):
        self.watch = None
        self.state = ""        # "", "stopping", "moving" or "starting"
        self.returns = []      # this run: {at_s, took_s, result, inference_log}
        self.t0 = None         # when the person started the policy of this run
        self.last = None       # ("held" | "failed" | "unknown", time) of the last judged grasp
        self._cancel = ""

    @property
    def busy(self):
        return bool(self.state)

    def arm(self, fails):
        """A new policy launch: the check with this many failed grasps in a row, or off (0)."""
        self.watch = grasp_watch.GraspWatch(fails) if fails else None
        self.state, self.returns, self.t0, self.last, self._cancel = "", [], None, None, ""

    def policy_started(self):
        """The node says "Policy started.": by a person (a new run), or by this check after a move back."""
        if self.state == "starting":
            if self.returns:
                self.returns[-1]["inference_log"] = inference.log_file   # the node begins a new log file at each start
            return
        self.returns, self.t0, self.last = [], time.time(), None
        if self.watch is not None:
            self.watch.reset()

    def current_fresh(self):
        times = monitor.stamps.get("hand_current") if monitor else None
        return bool(times and time.time() - times[-1] <= self.CURRENT_MAX_AGE_S)

    def feed(self, hand):
        """One policy step (called from the ROS thread): the policy's hand output."""
        if self.watch is None or self.busy or not (inference.running and inference.policy_on) or inference.preview:
            return
        current = monitor.tele.get("hand_current") if self.current_fresh() else None
        thumb = current[grasp_watch.THUMB_JOINT] if current and len(current) > grasp_watch.THUMB_JOINT else None
        outcome = self.watch.step(hand_flex(hand), thumb)
        if outcome:
            self.last = (outcome, time.time())
        if self.watch.due:
            self.watch.clear_streak()
            self.state, self._cancel = "stopping", ""
            threading.Thread(target=self._go_back, daemon=True).start()

    def cancel(self, why):
        """A person stopped the policy or the launch: no new start, and a move in progress stops."""
        if not self.busy:
            return
        self._cancel = why
        if self.state == "moving":
            try:
                operate.move_stop()
            except Exception:
                pass

    def _wait(self, cond, seconds):
        end = time.time() + seconds
        while time.time() < end:
            if cond():
                return True
            if self._cancel or not inference.running:
                return False
            time.sleep(0.05)
        return cond()

    def _go_back(self):
        began = time.time()
        entry = {"at_s": round(began - (self.t0 or began), 1), "took_s": None, "result": "", "inference_log": None}
        self.returns.append(entry)
        again = inference.active if inference.active in inference.spec else None   # colour switch: the same policy (red, blue or yellow specialist) runs again
        result = ""
        try:
            monitor.policy_command("stop")
            if not self._wait(lambda: not inference.policy_on, 3.0):
                result = self._cancel or "the policy did not stop"
                return
            self._wait(lambda: not monitor.commands_flowing, 2.0)   # the move is refused while commands still arrive
            if self._cancel or not inference.running:
                result = self._cancel or "the policy launch stopped"
                return
            self.state = "moving"
            moved = ""
            try:
                operate.move2center()
                self._wait(lambda: time.time() >= monitor.move_until, 30.0)
            except (ControlError, HTTPException) as exc:
                moved = f"no move ({getattr(exc, 'detail', None) or exc})"
            if self._cancel or not inference.running:
                result = self._cancel or "the policy launch stopped"
                return
            due = demo.stop_due() if demo.current else ""
            if due:   # the run's time ran out during the move: it ends here, as the Demo day card would end it
                _demo_stop.update(sent=time.time(), reason=f"stopped by APE: {due}")
                if evals.state == "running" and evals.current and not evals.current.get("end_reason"):
                    evals.current["end_reason"] = "demo_time"
                result = "the run's time was over"
                return
            self.state = "starting"
            operate.relax_after_start, operate.hand_open_until = False, None
            operate._torque(True)   # the fingers need power to follow the policy
            inference.switch_fresh = True   # keep what the colour switch saw at the start of the run
            monitor.policy_command(f"start {again}" if again else "start")
            if self._wait(lambda: inference.policy_on, 3.0):
                result = "policy started again" + (f", {moved}" if moved else " at the center pose")
            else:
                result = self._cancel or "the policy did not start again"
                inference.note = "Failed-grasp check: the policy did not start again after the move to the center pose. See the Log."
        except Exception as exc:
            result = f"error: {type(exc).__name__}: {exc}"
        finally:
            entry["took_s"], entry["result"] = round(time.time() - began, 1), result
            if self.watch is not None:
                self.watch.reset()
            self.state = ""   # last: until here the run counts as going on

    def info(self):
        w = self.watch
        return {"fails": w.limit if w else 0, "state": self.state, "streak": w.streak if w else 0, "counts": dict(w.counts) if w else None,
                "returns": [dict(r) for r in self.returns], "current_fresh": self.current_fresh(),
                "last": {"outcome": self.last[0], "ago": round(time.time() - self.last[1], 1)} if self.last else None}


grasp_guard = GraspGuard()
inference = InferenceProc()


def _background_paused():
    """Why the background encoder must not run now ("" = it may)."""
    if inference.policy_on:
        return "a policy is running"
    if demo.on:
        return "demo day mode is on"
    if evals.busy:
        return "an evaluation is being recorded"
    return ""


def _background_hold():
    """Why the background task must wait right now ("" = it may run): a demo is being recorded, reviewed or saved.
    Since 2026-12-03 it never waits for a recording (the team saw no CPU problem, and the disk fills up when raw files
    wait); APE_ENCODE_WHILE_RECORDING=0 brings the hold back."""
    if os.environ.get("APE_ENCODE_WHILE_RECORDING") != "0":
        return ""
    return "a demo is being recorded" if operate.rec in ("recording", "review", "saving") or operate.rec_starting else ""


def _start_transfer(dataset):
    """Called by the background worker once its current task is done: archive what is missing, copy, verify."""
    if job.running:
        bg.request_transfer(dataset)   # try again when the other job ends
        return
    job.dataset = "transfer " + dataset
    job.start([*BACKGROUND, *station.transfer_command(dataset)], cwd=WORKSPACE)


# Encodes every new demo into its video archive as soon as it is saved, then checks its raw file (lowest priority).
bg = Background(station, _background_paused, lambda: job.running, _start_transfer, WORKSPACE / "work" / "ape_background.log",
                hold=_background_hold)
# The arm teleop node on its own, so Move to center works without the station launch. Paused it publishes
# nothing; it only sends arm targets during a move. Stopped before a station launch, which brings its own.
mover = PtyProcess("mover")
relay = PtyProcess("relay")   # experiments/ros1_impedance_relay.py, started from the Demo day card with the impedance controller
PROCS = {"nuc": nuc, "teleop": teleop, "recording": recording, "job": job, "inference": inference, "mover": mover, "relay": relay}
monitor = None


def cleanup():
    """Ctrl-C everything this page started and give it time to exit cleanly."""
    live.stop()
    bg.stop()
    if recording.running and _logger_saving():
        # Stopping now would lose the demo being saved (see _logger_saving); give the conversion up to 10 min.
        print("The logger is still saving a demo: waiting for it (up to 10 min) before stopping the recording launch...", flush=True)
        end = time.time() + 600
        while time.time() < end and recording.running and _logger_saving():
            time.sleep(1)
    for p in (teleop, recording, inference, job):
        p.stop(grace=10)
    if nuc.state in ("launching", "running"):
        print("Stopping the NUC controller...", flush=True)
        nuc.stop_controller()
    end = time.time() + 15
    while time.time() < end and (teleop.running or recording.running or inference.running or nuc.state in ("launching", "running")):
        time.sleep(0.2)
    if nuc.running:
        nuc.stop(grace=3)
        end = time.time() + 5
        while time.time() < end and nuc.running:
            time.sleep(0.2)


@asynccontextmanager
async def lifespan(app):
    global monitor
    monitor = RosMonitor()
    threading.Thread(target=operate.supervise, daemon=True).start()
    threading.Thread(target=policy_watch, daemon=True).start()
    threading.Thread(target=eval_watch, daemon=True).start()
    threading.Thread(target=placement_watch, daemon=True).start()
    threading.Thread(target=camera_watch, daemon=True).start()
    threading.Thread(target=station_watch, daemon=True).start()
    threading.Thread(target=recovery_watch, daemon=True).start()
    threading.Thread(target=switch_watch, daemon=True).start()
    threading.Thread(target=demo_watch, daemon=True).start()
    threading.Thread(target=tracker.run, daemon=True).start()
    (WORKSPACE / "work").mkdir(exist_ok=True)
    bg.start()
    yield
    mover.stop(grace=3.0)


app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")


@app.get("/")
def index():
    return FileResponse(HERE / "static" / "index.html", headers={"Cache-Control": "no-store"})



@app.get("/api/status")
def status():
    own = {p.pid for p in PROCS.values() if p.pid}
    usage = _disk_usage()
    return {
        "procs": {k: p.info() for k, p in PROCS.items()},
        "external": external_launches(own),
        "ros": monitor.info() if monitor else {},
        "operate": operate.info(),
        "rates": monitor.rates() if monitor else {},
        "calibration": station.calibration(),
        "job_dataset": job.dataset,
        "disk_free_gb": round(usage.free / 1e9, 1),
        "datasets_dir": str(RAW),
        "hf_repo": station.hf_repo(),
        "features": ["lighting", "meta", "description", "orientation", "inference", "timing", "eval", "mover", "eval_upload", "background", "discard", "franka_config", "target", "placement", "target_auto", "station_check", "recovery", "demo"],
        "background": bg.info(),
        "placement": guide.info(operate.dataset or None),
        # items: what the box shows; camera: side camera position; check: every value the station check has right now
        "recovery": recovery.info(),
        "station": {"items": station_items(), "camera": camwatch.status() if camwatch else None, "check": stcheck.meta()},
        "eval": {**evals.info(), "live": live.info()},
        "demo": demo_status(),
        "time": time.time(),
    }


def _disk_usage():
    return shutil.disk_usage(next(p for p in (RAW, DATA, WORKSPACE, Path.home()) if p.exists()))


def disk_free_gb():
    return _disk_usage().free / 1e9


recovery = recovery_mode.Recovery(sys.modules[__name__], SETTINGS_FILE)   # teleop recovery mode (recovery.py)


def recovery_watch():
    """Background loop: recovery mode's auto-save, policy restart and run links (recovery.py)."""
    while True:
        time.sleep(0.1)
        try:
            recovery.watch()
        except Exception as exc:
            recovery.message, recovery.level = f"Recovery mode error: {type(exc).__name__}: {exc}", "bad"


@app.post("/api/recovery/{action}")
async def recovery_control(action: str, request: Request):
    """Teleop recovery mode: takeover {labels}, cancel_resume, settle {value}, resume_s {value}, label {label, provoked} (failure label of
    the recovery demo just recorded, or a correction of the last saved one)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    actions = {
        "takeover": lambda: recovery.take_over(body.get("labels") if isinstance(body.get("labels"), dict) else None),
        "cancel_resume": recovery.cancel_resume,
        "settle": lambda: recovery.set_settle(body.get("value")),
        "resume_s": lambda: recovery.set_resume_s(body.get("value")),
        "label": lambda: recovery.set_label(str(body.get("label") or ""), bool(body.get("provoked"))),
    }
    if action not in actions:
        raise HTTPException(404)
    try:
        note = await asyncio.to_thread(actions[action])
    except (recovery_mode.RecoveryError, ControlError) as exc:
        raise HTTPException(409, str(exc))
    return {"note": note or "", "recovery": recovery.info(), "operate": operate.info()}


def _station_guard(what):
    """Recording and live policy starts wait until every changed config file has been confirmed in the page."""
    todo = stcheck.blocking()
    if todo:
        raise ControlError(f"Station check: {', '.join(i['title'] for i in todo)}. Confirm in the box at the top of the page "
                           f"before {what}, or put the file back as it was.")


@app.post("/api/station/confirm")
async def station_confirm(request: Request):
    """A person confirms that a changed config file is intended: {key: <file key>, note}."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        entry = stcheck.confirm(str(body.get("key", "")), body.get("note", ""))
    except ValueError as exc:
        raise HTTPException(409, str(exc))
    return {"confirmed": entry, "items": station_items()}


@app.post("/api/station/adopt")
async def station_adopt(request: Request):
    """The changed config file becomes the reference from now on: {key: <file key>, note (required)}. The reference it
    replaces is kept in data/station_reference/ (history)."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        entry = stcheck.adopt(str(body.get("key", "")), body.get("note", ""))
    except (ValueError, KeyError) as exc:
        raise HTTPException(409, str(exc) or "Unknown file.")
    return {"adopted": entry, "items": station_items()}


def hand_only_launch():
    return recording.running and getattr(recording, "mode", None) == "hand_only"


def _ensure_mover(key):
    """Make sure a node answers the move service. Without the station launch, start the arm teleop node on its own.
    Returns True if it was started just now."""
    if monitor.ready(key):
        return False
    if teleop.running or recording.running:
        raise ControlError("The station launch is running, but its arm teleop node does not answer. Check its Log.")
    own = {p.pid for p in PROCS.values() if p.pid}
    if any(e in ("teleop", "recording") for e in external_launches(own)):
        raise ControlError("A station launch runs in a terminal outside this page, and its arm teleop node does not answer.")
    if not mover.running:
        mover.start(ros2_cmd("run", "experiments", "run_teleop_rokoko.py", "--ros-args", "-r", "__node:=ape_arm_mover",
                             "-p", "interactive:=false", "-p", "enable_left:=false", "-p", "enable_right:=true"),
                    cwd=WORKSPACE, env=ROS_ENV)
    end = time.time() + 25.0
    while time.time() < end and not monitor.ready(key):
        if not mover.running:
            raise ControlError(f"The arm mover stopped (exit code {mover.exit_code}). See the APE terminal.")
        time.sleep(0.3)
    if not monitor.ready(key):
        raise ControlError("The arm mover did not start within 25 s.")
    return True


def _stop_mover():
    """Before a station launch: it starts its own arm teleop node with the same services."""
    if not mover.running:
        return
    if monitor and monitor.moving:
        raise HTTPException(409, "The arm is still moving to the center pose. Wait, or stop the move first.")
    mover.stop(grace=5.0)
    end = time.time() + 15.0
    while mover.running and time.time() < end:
        time.sleep(0.2)
    if mover.running:
        raise HTTPException(409, "The arm mover for Move to center did not stop. Try again.")


LOGGER_PART_FRESH_S = 60   # a raw .h5.part written to within this time: the logger is converting it right now


def _logger_saving():
    """Why stopping the recording launch now would lose a demo, or "" if it would not. Ctrl-C kills the logger in the
    middle of its .h5 conversion; the half file stays as .h5.part and the bag is deleted at the next Start (two s17
    demos were lost that way on 2026-11-28, 23:33 and 23:45)."""
    if operate.rec == "saving":
        return "The logger is still saving the last demo. Wait until it says Saved, then stop the launch."
    # A conversion this page did not start or lost track of (APE restarted, a timed-out call): its .h5.part grows.
    now = time.time()
    for part in [*RAW.glob("*/*.h5.part"), *(station.data / "archive").glob("*/.*.partial"),
                 *(station.data / "archive").glob("*/.*.other.h5")]:   # the last two: a live archive being put together
        try:
            if now - part.stat().st_mtime < LOGGER_PART_FRESH_S:
                return f"The logger is still writing {part.parent.name}/{part.name}. Wait until it is done, then stop the launch."
        except OSError:
            pass
    return ""


def _launch_guard():
    if teleop.running or recording.running or inference.running:
        raise HTTPException(409, "A launch is already running (station launch or policy). Stop it first: they start the same hand and camera nodes.")
    own = {p.pid for p in PROCS.values() if p.pid}
    ext = [e for e in external_launches(own) if e in ("teleop", "recording", "inference")]
    if ext:
        raise HTTPException(409, f"A {ext[0]} launch is already running in a terminal outside this page. Stop it there first.")


# -- running a trained policy --------------------------------------------------------
def _live_state():
    """What the checks compare the training data with: read from the robot right now, None where unknown."""
    now = time.time()
    fresh = bool(monitor and monitor.robot_stamp and now - monitor.robot_stamp < 2.0)
    return {
        "ee_params": getattr(monitor, "ee_params", None) if fresh else None,
        "arm": monitor.tele.get("arm") if monitor and monitor.arm_stamp and now - monitor.arm_stamp < 2.0 else None,
        "robot": monitor.info()["robot"] if monitor else None,
    }


def _failed(result):
    return [i["title"] for i in result["items"] if i["status"] == "bad"]


def _folder_gb(folder):
    total = 0
    try:
        for root, _, files in os.walk(folder):
            for f in files:
                try:
                    total += os.path.getsize(os.path.join(root, f))
                except OSError:
                    pass
    except OSError:
        pass
    return round(total / 1e9, 1)


def _relax_after_policy():
    """After a live policy stops: switch the hand motors off once its commands have ended, as after teleop."""
    end = time.time() + 3.0
    while time.time() < end and monitor.hand_following:
        time.sleep(0.1)
    if not inference.policy_on:
        operate._torque(False)


def hand_open_pose():
    """The open hand pose (17 joint angles, rad) from the inference config, read fresh each time; None if not set."""
    try:
        import yaml
        pose = (yaml.safe_load(INFERENCE_CFG.read_text()) or {}).get("hand_open_pose")
    except Exception:
        return None
    return [float(v) for v in pose] if pose and len(pose) == 17 else None


def policy_uses_target(run):
    """True if the run was trained with task_command.enabled (rwr_il)."""
    return bool(next((r for r in policies.list_runs() if r["name"] == run), {}).get("task_command"))


def policy_command(action, override=False, demo_run=False):
    """Start, stop or reset the loaded policy, or move the arm to the center pose.
    Every live start is recorded as an evaluation run (card 5) until the policy stops.
    demo_run: started from the Demo day card: failed checks and the station check never block it (they are shown in the
    card), and the run is entered in the demo scoreboard."""
    if action not in ("start", "stop", "reset", "init_arm"):
        raise ControlError("Unknown policy command.")
    if not inference.running:
        raise ControlError("Start the policy launch first.")
    if action == "stop":   # always allowed; it also ends a move to the center pose
        grasp_guard.cancel("stopped by the operator")
        if evals.state == "running" and not evals.current["end_reason"]:
            evals.current["end_reason"] = "operator"   # the evaluation of this run ends with it
        monitor.policy_command("stop")
        if not inference.preview:
            threading.Thread(target=_relax_after_policy, daemon=True).start()
        return ""
    if not inference.node_ready():
        raise ControlError("The policy is still loading. Wait until the card says it is ready.")
    if grasp_guard.busy:
        raise ControlError("The failed-grasp check is bringing the arm back to the center pose and starts the policy again by itself. Press Stop policy to end the run.")
    if inference.init == "moving":
        raise ControlError("The arm is still moving to the center pose. Wait, or press Stop policy.")
    if monitor.moving:
        raise ControlError("The arm is still moving to a pose. Wait, or stop the move first.")
    if inference.policy_on:
        raise ControlError("The policy is already running." if action == "start" else "Stop the policy first.")
    if action in ("start", "init_arm") and recovery.operator_has_control():
        raise ControlError("The operator has control (teleop recovery mode). Wait until the recovery demo is saved.")
    if action == "start" and recovery.phase == "resuming":
        recovery.cancel_resume()   # started by hand during the countdown
    if action == "start" and policy_uses_target(inference.run) and not target.message():
        raise ControlError("This policy was trained with the target-colour command. Switch the Target panel on "
                           "(Operate card) and set a target first; without it the policy does not move.")
    if action == "reset":
        monitor.policy_command("reset")
        return "Policy state reset."
    if action == "init_arm" and inference.preview:
        raise ControlError("In preview nothing is sent to the arm. Start the launch live to move it.")
    if not inference.preview:   # from here on the robot moves
        ready, why = _robot_ready()
        if not ready:
            raise ControlError(why)
    if action == "init_arm":   # the same pose as Move to center in the Operate card; here the inference node drives the arm
        pose = inference.init_pose
        if not inference.arm_init or not pose:
            raise ControlError("This launch cannot move the arm to the center pose. Stop it and start the policy launch live again.")
        if any(abs(a - b) > 1e-4 for a, b in zip(pose, operate.center_pose())):
            raise ControlError("The center pose rotation correction was changed after this policy launch started. Stop the launch and start it again to use the new value.")
        dist = operate._distance(pose[:3])
        if dist is None:
            raise ControlError("The arm position is unknown.")
        if dist > MAX_MOVE_M:
            raise ControlError(f"The center pose is {dist * 100:.0f} cm away, more than the {MAX_MOVE_M * 100:.0f} cm limit. Bring the arm closer first.")
        inference.ask_init()
        monitor.policy_command("init_arm")
        seconds = max(1, round(dist / 0.02))
        return f"The arm is moving to the center pose: {dist * 100:.0f} cm, about {seconds} s." + operate.open_hand(time.time() + seconds)
    if not inference.preview and not demo_run:
        _station_guard("a live policy run")
    if demo_run and (inference.preview or not demo.on):
        raise ControlError("Demo day runs need demo mode on and a live launch.")
    run, ckpt, decision = inference.run, inference.ckpt, None
    if inference.spec:   # colour switch: look at the cube now, then start the policy for its colour
        decision = _switch_decide()
        inference.switch, inference.switch_fresh = decision, True
        if decision["policy"] in inference.spec:
            run, ckpt = inference.spec[decision["policy"]]
    try:
        result = policies.check(run, ckpt, _live_state())
    except PolicyError as exc:
        raise ControlError(str(exc))
    note = ""
    if not inference.preview:
        failed = _failed(result)
        if failed and not override and not demo_run:
            raise ControlError("Not started, because a check failed" + (f" for {run}" if decision else "") + ": " + "; ".join(failed) + ". Fix it, or confirm in the page that you want to run anyway.")
        operate.relax_after_start = False
        operate.hand_open_until = None   # the policy takes the open hand over
        note = operate._torque(True)   # the fingers need power to follow the policy
    trial_id = None
    if not inference.preview:   # a preview moves nothing, so there is nothing to evaluate
        try:   # recording begins before the policy does, so the first moment is in it; it never keeps the policy from starting
            meta = _eval_meta(_failed(result), run, ckpt, decision)
            if demo_run:
                meta["demo_day"] = demo.meta()
            trial_id = _eval_begin(meta)
        except Exception as exc:
            note = (note + " " if note else "") + f"This run is not being evaluated: {exc}"
    if decision:
        what = f"{decision['colour']} cube" if decision["colour"] else f"cube colour unclear ({decision['problem']})"
        note = (note + " " if note else "") + f"Colour switch: {what}, so the {decision['policy'] if decision['policy'] in inference.spec else 'all-colour'} policy runs ({run})."
    try:
        monitor.policy_command(f"start {decision['policy']}" if decision and decision["policy"] in inference.spec else "start")
    except Exception:
        evals.cancel()
        raise
    if demo_run:
        _demo_stop.update(sent=0.0, reason="")   # reset here, not in demo_watch: a Stop may come before it looks
        demo.begin(trial_id, time.time(), run, ckpt, decision)
    return note


def policy_watch():
    """Background loop: stops a live policy when the robot can no longer follow it, and notes a successful preview."""
    not_ready_since = None
    while True:
        time.sleep(0.25)
        try:
            if monitor is not None and inference.running:
                inference.node_ready()   # keeps its bookkeeping current while no page is open
            if monitor is None or not inference.running or not inference.policy_on:
                not_ready_since = None
                continue
            if inference.preview:
                if monitor.policy_running and not inference.marked:
                    inference.marked = True
                    policies.mark_previewed(*inference.active_policy())
                continue
            ready, why = _robot_ready()
            if ready:
                not_ready_since = None
                continue
            not_ready_since = not_ready_since or time.time()
            if time.time() - not_ready_since > 0.5:
                # Otherwise the policy keeps sending targets, and the arm would jump to the newest one when the controller restarts.
                monitor.policy_command("stop")
                inference.note = "The policy was stopped by APE: " + why + " Recover the robot before starting the policy again."
                threading.Thread(target=_relax_after_policy, daemon=True).start()
                not_ready_since = None
                time.sleep(1.0)
        except Exception:
            pass


# ---------------------------------------------------------------------------------------------------------------------
# Demo day card (demo_day.py, added 2026-12-06): graded runs under the rules update of 2026-12-06 (six 30 s runs per
# subtask, median). The card launches the chosen policy live, moves the arm to the start pose, starts and stops runs and
# keeps the scoreboard. Its checks never block a run: they are shown, and the team decides what to fix (person's decision).

IMPEDANCE_POSE_MAX_AGE_S = 0.5


def _robot_ready(listening=True):
    """(ready, why not) before a live policy start or a move, and while a live policy runs.
    listening=False (the smooth moves): multipanda's "controller listening" is not required, as before 2026-12-06.
    multipanda: its robot state must say Ready and the controller must listen for arm commands.
    Demo mode with the ROS 1 impedance controller (experiments/ROS1_IMPEDANCE.md): multipanda's robot state does not
    exist there, so the arm pose that ros1_impedance_relay.py republishes (about 30 Hz) stands in for it. A reflex is
    then only noticed when that pose stops; watch Franka Desk."""
    if monitor is None:
        return False, "ROS is not available."
    if demo.on and demo.controller == "impedance":
        if not relay.running:
            return False, "The relay to the ROS 1 impedance controller is not running. Start it in the Demo day card."
        age = time.time() - monitor.arm_stamp if monitor.arm_pos else None
        if age is None or age > IMPEDANCE_POSE_MAX_AGE_S:
            return False, ("No arm pose from the ROS 1 impedance controller " + ("yet." if age is None else f"for {age:.1f} s.")
                           + " Check the controller, franka_relay_fast.py and the bridge on the NUC.")
        return True, ""
    robot = monitor.info()["robot"]
    if not robot:
        return False, "The Franka controller is not running. Start it first (section 1)."
    if robot["mode"] != "ready":
        return False, f"The robot is not ready ({robot['mode'].replace('_', ' ')}). Restart the controller first."
    if listening and not monitor.checks.get("controller_listening"):
        return False, "The Franka controller is not listening for arm commands."
    return True, ""


_demo_checks = {"key": None, "at": 0.0, "failed": []}


def _demo_failed_checks(p):
    """Failed policy checks of a preset (both policies of the colour switch), at most every 10 s."""
    key = (p["run"], p["ckpt"]) + tuple(p.get(f"{c}_{x}", "") for c in colour_switch.COLOURS for x in ("run", "ckpt"))
    if _demo_checks["key"] == key and time.time() - _demo_checks["at"] < 10.0:
        return _demo_checks["failed"]
    failed = []
    for run, ckpt, label in ((p["run"], p["ckpt"], ""), *((p.get(f"{c}_run"), p.get(f"{c}_ckpt"), f"{c} policy: ") for c in colour_switch.COLOURS)):
        if not run or not ckpt:
            continue
        try:
            failed += [label + t for t in _failed(policies.check(run, ckpt, _live_state()))]
        except PolicyError as exc:
            failed.append(label + str(exc))
    _demo_checks.update(key=key, at=time.time(), failed=failed)
    return failed


def _grasp_text(n):
    return f"the failed-grasp check at {n}" if n else "the failed-grasp check off"


DEMO_START_POSES = {"center": CENTER_POS, "drop_red": DROP_POS["red"]}


def demo_preflight():
    """The Demo day card's checks: {title, status ok|warn|bad|info, text}. Shown only; nothing here blocks a run."""
    p, items = demo.preset(), []

    def add(title, status, text):
        items.append({"title": title, "status": status, "text": text})

    impedance = demo.controller == "impedance"
    ready, why = _robot_ready()
    add("Controller", "ok" if ready else "bad",
        why if not ready else "ROS 1 impedance controller: the arm pose arrives through the relay." if impedance else "multipanda: Ready, listening for arm commands.")
    robot = monitor.info()["robot"] if monitor else None
    if impedance:
        if robot:
            add("Controller", "warn", "multipanda's robot state arrives too: only one controller may drive the arm.")
        add("End-effector settings", "info", "Cannot be read with the ROS 1 impedance controller. Check them in Franka Desk "
            "(our values: hand 1.33 kg, centre of mass 2 / -2 / 5 cm, flange-to-end-effector offset 0).")
    else:
        fc = monitor.franka_config() if monitor else {"state": "unknown", "text": "ROS is not available."}
        add("End-effector settings", {"ok": "ok", "unknown": "warn"}.get(fc.get("state"), "bad"), fc.get("text", ""))
    want = (p["run"], p["ckpt"], {c: (p[f"{c}_run"], p[f"{c}_ckpt"]) for c in colour_switch.COLOURS if p.get(f"{c}_run")})
    if not p["run"] or not p["ckpt"]:
        add("Policy", "bad", f"Choose the policy for subtask {demo.subtask}.")
    elif not inference.running:
        add("Policy launch", "bad", "Not running. Press Start launch.")
    elif inference.preview:
        add("Policy launch", "bad", "A preview is running: nothing reaches the arm. Stop it and press Start launch.")
    elif (inference.run, inference.ckpt, inference.spec) != want:
        add("Policy launch", "warn", f"The launch runs {inference.run}" + "".join(f" + {c} {r}" for c, (r, _) in inference.spec.items())
            + f", not the policy chosen for subtask {demo.subtask}. Stop the launch and start it again.")
    elif not inference.node_ready():
        add("Policy launch", "warn", "Loading the policy.")
    else:
        add("Policy launch", "ok", "Live, policy loaded" + (f" (all {len(inference.spec) + 1} policies of the colour switch: all-colour + {', '.join(inference.spec)})." if inference.spec else "."))
    want_gr = demo.grasp_reset
    if inference.running and not inference.preview and (want_gr or inference.grasp_reset):
        if inference.grasp_reset != want_gr:
            add("Failed-grasp check", "warn", f"The launch was started with {_grasp_text(inference.grasp_reset)}, the card says {_grasp_text(want_gr)}. Stop the launch and start it again.")
        elif not grasp_guard.current_fresh():
            add("Failed-grasp check", "warn" if not inference.node_ready() else "bad", "No hand motor currents arrive: without them no grasp is judged and the arm is never sent back.")
        else:
            add("Failed-grasp check", "ok", f"On: after {want_gr} failed grasps in a row APE stops the policy, moves the arm to the center pose and starts the policy again.")
    hand = [x for x in (inference.problems or []) if "hand" in x.lower()]
    if inference.running and hand:
        add("ORCA hand", "bad", hand[-1][-200:] + " Plug in or power the hand, then start the launch again.")
    if p["run"] and p["ckpt"]:
        failed = _demo_failed_checks(p)
        add("Policy checks (card 4)", "warn" if failed else "ok", "; ".join(failed) if failed else "All passed.")
    todo = stcheck.blocking()
    add("Station check", "warn" if todo else "ok", ", ".join(i["title"] for i in todo) + " (see the box at the top)." if todo else "Nothing changed.")
    if p["run"] and policy_uses_target(p["run"]):
        msg = target.message()
        add("Target command", "ok" if msg else "bad", f"Target: {msg}." if msg else "This policy takes the target colour: switch the Target panel on (Operate card) and set it.")
    pose = DEMO_START_POSES[p["start_pose"]]
    dist = operate._distance(pose)
    name = demo_day.START_POSES[p["start_pose"]].lower()
    add("Start pose", "warn" if dist is None or dist > 0.03 else "ok",
        "The arm position is unknown." if dist is None else f"The arm is {dist * 100:.0f} cm from the {name}." if dist > 0.03 else f"At the {name}.")
    lv = live.info()
    add("Live count", "ok" if lv["fresh"] else "warn", "Running: placements are counted." if lv["fresh"] else "Not running: the runs get no live count (the TA's count is what matters).")
    free = disk_free_gb()
    add("Disk space", "bad" if free < 10 else "warn" if free < 25 else "ok", f"{free:.0f} GB free (a 45 s run's log is about 1 GB).")
    add("Background jobs", "info", "Encoding and copying wait while demo mode is on.")
    return items


def demo_status():
    try:
        d = demo.info(live.info()["placed"] if demo.current else None)
        d["preflight"] = demo_preflight() if demo.on else []
    except Exception as exc:   # never break /api/status
        d = {"on": demo.on, "error": f"{type(exc).__name__}: {exc}"}
    d["relay"] = {"running": relay.running, "exit_code": relay.exit_code}
    return d


_demo_stop = {"sent": 0.0, "reason": ""}


def demo_watch():
    """Background loop: stops the policy of a Demo day run after the TA's 30 s (+ margin), or after the longest run when
    the TA clock was not marked, and enters the run's result when its policy has stopped (for any reason)."""
    seen = {"entry": None, "on": False}
    while True:
        time.sleep(0.2)
        try:
            cur = demo.current
            if not cur:
                seen.update(entry=None, on=False)
                continue
            entry = cur[1]
            if seen["entry"] is not entry:
                seen.update(entry=entry, on=False)
            # the node has started this run's policy: its "Policy started." line came after the start was asked for
            if inference.policy_since and inference.policy_since >= entry["t0"] - 1.0:
                seen["on"] = True
            if inference.running and inference.policy_on:
                why = demo.stop_due()
                if why and time.time() - _demo_stop["sent"] > 2.0:
                    _demo_stop.update(sent=time.time(), reason=f"stopped by APE: {why}")
                    if evals.state == "running" and evals.current and not evals.current.get("end_reason"):
                        evals.current["end_reason"] = "demo_time"
                    policy_command("stop")
                continue
            if grasp_guard.busy:
                continue   # the failed-grasp check is bringing the arm back: the run goes on
            if not seen["on"] and time.time() - entry["t0"] < 6.0:
                continue   # the start command is on its way to the inference node
            reason = _demo_stop["reason"] or (inference.note if inference.note else "") or ("the policy launch stopped" if not inference.running else "stopped")
            if not seen["on"]:
                reason = "the policy did not start (see the Log in card 4)"
            demo.finish(live.info()["placed"], reason)
            demo.message = f"Run {entry['n']} of {cur[0]} ended: {reason}."
        except Exception:
            pass


@app.post("/api/demo/settings")
async def demo_settings(request: Request):
    """on, subtask, controller, margin_s, max_run_s, grasp_reset, preset {subtask, run, ckpt, red_run, red_ckpt, start_pose}."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        demo.set(body if isinstance(body, dict) else {})
    except demo_day.DemoError as exc:
        raise HTTPException(409, str(exc))
    return demo_status()


@app.post("/api/demo/{action}")
async def demo_action(action: str, request: Request):
    """start, ta, stop, move (where: center | drop_red), run (subtask, n, official, note, remove), new_series (subtask),
    relay_start, relay_stop."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    body = body if isinstance(body, dict) else {}
    note = ""
    try:
        if action == "start":
            if not demo.on:
                raise ControlError("Switch demo mode on first.")
            if demo.current:
                raise ControlError("A run is already going on.")
            note = await asyncio.to_thread(policy_command, "start", True, True)
        elif action == "ta":
            demo.ta_clock()
        elif action == "stop":
            if demo.current:
                _demo_stop.update(sent=time.time(), reason="stopped by the operator")
            if inference.running:
                note = await asyncio.to_thread(policy_command, "stop")
        elif action == "move":
            where = body.get("where")
            if where == "center":
                note = await asyncio.to_thread(operate.move2center)
            elif where == "drop_red":
                note = await asyncio.to_thread(operate.move2drop, "red")
                note += operate.open_hand(monitor.move_until)   # a run starts here too: open hand, as after Move to center
            else:
                raise ControlError("Choose the center pose or the red drop pose.")
        elif action == "run":
            if body.get("remove"):
                demo.remove(str(body.get("subtask")), body.get("n"))
            else:
                demo.edit(str(body.get("subtask")), body.get("n"), {k: body[k] for k in ("official", "note") if k in body})
        elif action == "new_series":
            demo.new_series(str(body.get("subtask")))
        elif action == "relay_start":
            if relay.running:
                raise ControlError("The relay is already running.")
            robot = monitor.info()["robot"] if monitor else None
            if robot:
                note = "multipanda's robot state still arrives: stop multipanda on the NUC before the ROS 1 controller drives the arm."
            test_cmd = os.environ.get("APE_RELAY_TEST_CMD")   # tests only
            relay.start(json.loads(test_cmd) if test_cmd else ros2_cmd("run", "experiments", "ros1_impedance_relay.py"), cwd=WORKSPACE, env=ROS_ENV)
        elif action == "relay_stop":
            if inference.policy_on:
                raise ControlError("Stop the policy first: the relay carries its commands to the arm.")
            relay.stop()
        else:
            raise HTTPException(404)
    except (ControlError, demo_day.DemoError) as exc:
        raise HTTPException(409, str(exc))
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(400, f"Bad request: {exc}")
    return {"note": note or "", "demo": demo_status()}


@app.get("/api/policies")
def policy_list():
    return {"folder": str(POLICIES), "runs": policies.list_runs(), "logs_folder": str(INFERENCE_LOGS), "logs_gb": _folder_gb(INFERENCE_LOGS)}


@app.get("/api/policies/check")
def policy_check(run: str, ckpt: str):
    try:
        return policies.check(run, ckpt, _live_state())
    except PolicyError as exc:
        raise HTTPException(404, str(exc))


GRASP_RESET_MIN, GRASP_RESET_MAX = 2, 6


@app.post("/api/inference/start")
async def inference_start(request: Request):
    """Start the inference launch: cameras, ORCA hand and the policy. Nothing moves the arm until the policy is started."""
    body = await request.json()
    run, ckpt, preview = str(body.get("run", "")), str(body.get("ckpt", "")), bool(body.get("preview", True))
    red_run, red_ckpt = str(body.get("red_run") or ""), str(body.get("red_ckpt") or "")   # colour switch, optional
    try:
        _, path, config = policies.resolve(run, ckpt)
        result = await asyncio.to_thread(policies.check, run, ckpt, _live_state())
    except PolicyError as exc:
        raise HTTPException(400, str(exc))
    if config is None:
        raise HTTPException(400, result["items"][0]["text"])
    # colour switch, optional: a specialist policy per cube colour (red since 2026-12-04; blue, yellow since 2026-12-07)
    spec, spec_paths, red_failed = {}, {}, []
    for colour in colour_switch.COLOURS:
        c_run, c_ckpt = (red_run, red_ckpt) if colour == "red" else (str(body.get(f"{colour}_run") or ""), str(body.get(f"{colour}_ckpt") or ""))
        if not (c_run or c_ckpt):
            continue
        Name = colour.capitalize()
        try:
            _, c_path, c_config = policies.resolve(c_run, c_ckpt)
            c_result = await asyncio.to_thread(policies.check, c_run, c_ckpt, _live_state())
        except PolicyError as exc:
            raise HTTPException(400, f"{Name} policy of the colour switch: {exc}")
        if c_config is None:
            raise HTTPException(400, f"{Name} policy of the colour switch: " + c_result["items"][0]["text"])
        if (c_run, c_ckpt) == (run, ckpt):
            raise HTTPException(400, f"The {colour} policy is the same as the all-colour policy. Leave the {colour} policy empty instead.")
        if policy_uses_target(run) or policy_uses_target(c_run):
            raise HTTPException(400, "The colour switch cannot be used with a policy trained with the target-colour command.")
        spec[colour], spec_paths[colour] = (c_run, c_ckpt), c_path
        red_failed += [f"{colour} policy: {t}" for t in _failed(c_result)]
    _launch_guard()
    failed = _failed(result) + red_failed
    if failed and not preview and not body.get("override"):
        raise HTTPException(409, "Not started live, because a check failed: " + "; ".join(failed) + ". Fix it, or confirm in the page that you want to run anyway.")
    session = str((body.get("recovery") or {}).get("session") or "").strip() if isinstance(body.get("recovery"), dict) else ""
    try:   # failed-grasp check (GraspGuard): failed grasps in a row before the arm goes back to the center pose; 0 = off
        grasp_reset = int(body.get("grasp_reset") or 0)
    except (TypeError, ValueError):
        raise HTTPException(400, "Failed-grasp check: a whole number of failed grasps, or 0 for off.")
    if grasp_reset and not GRASP_RESET_MIN <= grasp_reset <= GRASP_RESET_MAX:
        raise HTTPException(400, f"Failed-grasp check: between {GRASP_RESET_MIN} and {GRASP_RESET_MAX} failed grasps in a row, or 0 for off.")
    if grasp_reset and session:
        raise HTTPException(400, "The failed-grasp check cannot be used in teleop recovery mode: the operator takes over there.")
    if preview:
        grasp_reset = 0   # a preview sends nothing to the arm
    if session:
        if not DATASET_NAME.match(session):
            raise HTTPException(400, "Session name: letters, digits, _ and - only, starting with a letter or digit, e.g. s22_2026-12-01_opA.")
        if not preview and disk_free_gb() < recovery_mode.MIN_FREE_GB:
            raise HTTPException(409, f"Only {disk_free_gb():.0f} GB disk space left: teleop recovery mode needs at least {recovery_mode.MIN_FREE_GB:.0f} GB. Clear transferred demos first.")
    args = ["launch", "experiments", "run_policy_inference.launch.py", f"policy_ckpt_path:={path}", f"preview:={'true' if preview else 'false'}"]
    if session:   # teleop recovery mode: Rokoko, retargeter, arm teleop and logger too; no images in the inference log
        args += [f"recovery_dataset:={session}", f"storage_base_path:={RAW}", "log_images:=false"]
        if archive_settings()["live_archive"]:
            args.append("live_archive:=true")   # take-over demos go straight into the video archive
    for colour, c_path in spec_paths.items():
        args.append(f"{colour}_policy_ckpt_path:={c_path}")
    arm_init, pose = not preview, None
    if arm_init:   # lets the node's init_arm command bring the arm to the center pose, the one Move to center uses in the Operate card
        pose = operate.center_pose()
        args += ["allow_arm_init:=true", "arm_init_pose:=[" + ",".join(f"{v:.6f}" for v in pose) + "]"]
    test_cmd = os.environ.get("APE_INFERENCE_TEST_CMD")   # tests only: a stand-in for the launch
    inference.begin(json.loads(test_cmd) + args[3:] if test_cmd else ros2_cmd(*args), run, ckpt, preview, arm_init, pose, spec=spec, grasp_reset=grasp_reset)
    grasp_guard.arm(grasp_reset)
    operate.reset(dataset=session or None)
    if session:
        recovery.launch_started(session, preview)
    else:
        recovery.session = None
    return inference.info()


@app.post("/api/inference/stop")
async def inference_stop(request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    if recovery.active and (recovery.operator_has_control() or operate.rec in ("recording", "review", "saving")) and not body.get("force"):
        raise HTTPException(409, "A recovery demo is being recorded or saved: stopping the launch now loses it.")
    grasp_guard.cancel("the policy launch was stopped")
    if inference.running and monitor:
        try:
            monitor.policy_command("stop")   # end the action stream before the nodes go down
        except ControlError:
            pass
    inference.stop()
    return inference.info()


@app.post("/api/inference/cmd/{action}")
async def inference_cmd(action: str, request: Request):
    try:
        body = await request.json()
    except Exception:
        body = {}
    try:
        note = await asyncio.to_thread(policy_command, action, bool(body.get("override")))
    except ControlError as exc:
        raise HTTPException(409, str(exc))
    return {"note": note or "", "inference": inference.info()}


# -- evaluation of policy runs -----------------------------------------------------------
def _git_commit():
    try:
        out = subprocess.run(["git", "-C", str(HERE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=3).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(HERE), "status", "--porcelain", "-uno"], capture_output=True, text=True, timeout=3).stdout.strip()
        return out + (" + uncommitted changes" if out and dirty else "")
    except Exception:
        return ""


def _eval_meta(failed=(), run=None, ckpt=None, switch=None):
    """What is stored with an evaluated run besides the recording: the policy and the station.
    run, ckpt: the policy that runs (default: the one the node started last). With the colour switch the run is kept
    under the policy that ran, and colour_switch says what was seen and which pair was loaded."""
    if run is None:
        run, ckpt = inference.active_policy()
    info = next((r for r in policies.list_runs() if r["name"] == run), {})
    extra = {}
    if inference.spec:
        extra["colour_switch"] = switch or {
            "colour": None, "policy": inference.active if inference.active in inference.spec else colour_switch.OTHER,
            "problem": "started outside this page: APE did not look at the cube",
            **{c: {"run": r, "ckpt": k} for c, (r, k) in inference.spec.items()}, "other": {"run": inference.run, "ckpt": inference.ckpt}}
    return {
        **extra,
        "run": run, "ckpt": ckpt, "algo": info.get("algo", ""), "dataset": info.get("dataset", ""),
        "note": "", "failed_checks": list(failed), "rwr_system_commit": _git_commit(),
        "target_at_start": target.message(),
        # since 2026-12-07: failed-grasp check of this launch (failed grasps in a row before the arm goes back; 0 = off).
        # When it acted is added at the end of the run: grasp_returns.
        "grasp_fail_reset": inference.grasp_reset,
        "recovery_mode": recovery.trial_meta(),   # started in teleop recovery mode: leave it out of policy comparisons
        "station": {"end_effector_parameters": getattr(monitor, "ee_params", None), "calibration": station.calibration(),
                    "center_yaw_deg": operate.center_yaw(), "hand_temp_start": monitor.tele.get("hand_temp") if monitor else None,
                    # since 2026-11-28: is the robot set up as always, and what the controller on the NUC is running with
                    "franka_config": monitor.franka_config() if monitor else None, "controller": None,
                    # since 2026-11-30: side camera position at the start, from the last two minutes (camera_shift.py)
                    "side_camera": camwatch.status(seconds=120.0) if camwatch else None,
                    "station_check": stcheck.meta()},
    }


def _eval_begin(meta):
    """Start recording a run, and read the controller's parameters into its record in the background (it takes seconds)."""
    trial_id = evals.begin(meta)
    trial = evals.current

    def work():
        snap = monitor.controller_snapshot() if monitor else None
        stcheck.feed_controller(snap)   # the station check compares it with the 29 Nov runs
        if trial is not None and isinstance(trial.get("station"), dict):
            trial["station"]["controller"] = snap   # the same dict that is written to trial.json when the run ends
    threading.Thread(target=work, daemon=True).start()
    return trial_id


def eval_watch():
    """Background loop: an evaluation follows the policy. Its clock starts when the policy starts and it is saved when the
    policy has stopped, whatever stopped it. A policy started outside this page (ros2 topic pub) is picked up as well."""
    seen = None   # start time of the last policy run that was picked up
    while True:
        time.sleep(0.1)
        try:
            if monitor is None:
                continue
            now, tr = time.time(), evals.current
            if inference.running and not live.running:   # the live count runs with the policy launch, also before the policy starts and in preview
                live.start()
            elif not inference.running and live.proc is not None:
                live.stop()
            on = inference.running and inference.policy_on and inference.policy_since and not inference.preview
            if evals.state == "idle":
                if on and inference.policy_since != seen:   # not started through this page: the first moment is missing
                    seen = inference.policy_since
                    _eval_begin(dict(_eval_meta(), started_outside_page=True))
                    evals.started(inference.policy_since, inference_log=inference.log_file)
                    live.reset(inference.policy_since)
            elif evals.state == "starting":
                if on and inference.policy_since >= tr["asked"] - 0.5:
                    seen = inference.policy_since
                    evals.started(inference.policy_since, inference_log=inference.log_file)
                    live.reset(inference.policy_since)
                elif now - tr["asked"] > 6.0:
                    evals.cancel("The run was not recorded: the inference node did not start the policy. See the Log in card 4.")
            elif evals.state == "running" and not on and not grasp_guard.busy:   # during a move back of the failed-grasp check the run goes on
                robot = monitor.info()["robot"]
                reason = "launch_stopped" if not inference.running else "robot" if inference.note else "stopped"
                evals.finish(reason, {
                    "robot_mode_at_end": robot["mode"] if robot else None, "stop_note": inference.note,
                    "timing": monitor.policy_timing(window=now - tr["t0"] + 5.0, since=tr["t0"]),
                    "policy_pauses": inference.pauses, "policy_slow_steps": inference.slow, "policy_problems": list(inference.problems),
                    "hand_temp_end": monitor.tele.get("hand_temp"), "live": live.result(),
                    # failed-grasp check: each move back {at_s, took_s, result, inference_log: the node's log file after it}
                    **({"grasp_returns": [dict(r) for r in grasp_guard.returns], "grasp_counts": dict(grasp_guard.watch.counts)}
                       if inference.grasp_reset and grasp_guard.watch is not None else {}),
                    # read again at the end: differs from station.end_effector_parameters if someone changed it during the run
                    "end_effector_parameters_end": getattr(monitor, "ee_params", None),
                })
        except Exception as exc:
            evals.message = f"Evaluation error: {type(exc).__name__}: {exc}"


def _draw_tracking(img):
    """Paint what the live count sees onto a workspace camera image (BGR): the floor's outline, the cube and its path.
    The number of placed cubes is shown by the page, as a badge over this image."""
    import cv2
    import numpy as np

    st = live.info()
    if not st["fresh"] or not st["size"]:
        return
    k = img.shape[1] / st["size"][0]
    scaled = lambda pts: [np.round(np.array(pts, dtype=float) * k).astype(np.int32)]
    if st["hull"]:
        cv2.polylines(img, scaled(st["hull"]), True, (255, 255, 255), 1, cv2.LINE_AA)
    trail = [p for p in st["trail"] if p]
    if len(trail) > 1:
        cv2.polylines(img, scaled(trail), False, (255, 255, 0), 2, cv2.LINE_AA)
    if st["cube"]:
        x, y, area = st["cube"]
        centre, radius = (int(round(x * k)), int(round(y * k))), int(round((area / 3.1416) ** 0.5 * k)) + 6
        cv2.circle(img, centre, radius, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.circle(img, centre, radius, (0, 255, 0) if st["at_surface"] else (255, 255, 0), 2, cv2.LINE_AA)   # green while it is at its surface
    text = st["problem"] or f"cube: {st['colour']}{'' if st['cube'] else ' (not seen)'}"   # the count itself is the page's badge (top right)
    for colour, thick in (((0, 0, 0), 4), ((255, 255, 255), 1)):
        cv2.putText(img, text, (10, img.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, colour, thick, cv2.LINE_AA)


@app.get("/api/eval")
def eval_list():
    trials = evals.trials()
    up = eval_upload.states(evals.folder, trials)   # is each run on the Training machine?
    return {"trials": [{**t, "upload": up.get(t["id"], "no")} for t in trials[:60]], "total": len(trials), "folder": str(evals.folder),
            "upload": {"host_set": bool(archive_settings()["host"]), "uploaded": sum(1 for v in up.values() if v == "uploaded"),
                       "changed": sum(1 for v in up.values() if v == "changed"), "different": sum(1 for v in up.values() if v == "different"),
                       "checked_at": eval_upload.read_status(evals.folder).get("checked_at", "")}}


@app.post("/api/eval/upload")
def eval_upload_start():
    """Copy the evaluated runs to the Training machine and verify them there by checksum (eval_upload.py). Deletes nothing there; here it deletes the full inference log of each run verified with its policy_log.h5, and the videos of each verified run (since 2026-12-03)."""
    if job.running:
        raise HTTPException(409, "Another processing or upload job is still running (card 3).")
    if inference.policy_on or evals.busy:
        raise HTTPException(409, "Stop the policy first: the run being recorded is not complete, and uploading could make the policy stall.")
    settings = archive_settings()
    if not settings["host"]:
        raise HTTPException(400, "No Training machine is set: add archive_host to static/local/station.json.")
    job.dataset = "eval upload"
    job.start([*BACKGROUND, *eval_upload.command(DATA, settings, WORKSPACE)], cwd=WORKSPACE)
    return job.info()


@app.post("/api/eval/trial/{trial_id}")
async def eval_update(trial_id: str, request: Request):
    try:
        return evals.update(trial_id, await request.json())
    except EvalError as exc:
        raise HTTPException(404, str(exc))


@app.get("/api/eval/trial/{trial_id}/{cam}.mp4")
def eval_video(trial_id: str, cam: str):
    try:
        return FileResponse(evals.video(trial_id, cam), media_type="video/mp4")
    except EvalError as exc:
        raise HTTPException(404, str(exc))


@app.post("/api/teleop/start")
async def teleop_start(request: Request):
    body = await request.json()
    _launch_guard()
    await asyncio.to_thread(_stop_mover)
    args = ["launch", "experiments", "teleop_rokoko.launch.py", "enable_keyboard_runner:=false"]
    if not body.get("hand", True):
        args.append("enable_hand_controller:=false")
    teleop.start(ros2_cmd(*args), cwd=WORKSPACE, env=ROS_ENV)
    teleop.hand = bool(body.get("hand", True))
    operate.reset()
    return teleop.info()


@app.post("/api/recording/start")
async def recording_start(request: Request):
    body = await request.json()
    name = str(body.get("dataset_name", "")).strip()
    if not DATASET_NAME.match(name):
        raise HTTPException(400, "Session name: letters, digits, _ and - only, starting with a letter or digit, e.g. s03_2026-11-24_opA.")
    _launch_guard()
    await asyncio.to_thread(_stop_mover)
    args = [
        "launch", "experiments", "record_demonstration.launch.py",
        f"storage_base_path:={RAW}", f"dataset_name:={name}", "enable_keyboard_runner:=false",
    ]
    if archive_settings()["live_archive"]:
        args.append("live_archive:=true")   # the cameras are encoded while recording; no raw .h5 (live_archive.py)
    if not body.get("hand", True):
        args.append("enable_hand_controller:=false")
    recording.hand, recording.mode = bool(body.get("hand", True)), "full"
    recording.start(ros2_cmd(*args), cwd=WORKSPACE, env=ROS_ENV)
    operate.reset(dataset=name)
    return recording.info()


@app.post("/api/hand_only/start")
def hand_only_start():
    """Gloves, retargeter and ORCA hand without the arm: no arm teleop, cameras or logger.
    It runs in the station launch's slot, so the same Stop button, Log and guards apply."""
    _launch_guard()
    _stop_mover()
    recording.hand, recording.mode = True, "hand_only"
    recording.start(ros2_cmd("launch", "experiments", "teleop_rokoko.launch.py", "teleop_arm:=false", "enable_keyboard_runner:=false"),
                    cwd=WORKSPACE, env=ROS_ENV)
    operate.reset()
    return recording.info()


@app.post("/api/ctl/{action}")
async def control(action: str, request: Request):
    """Teleop and recording controls: the keyboard runner's steps as buttons."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    on = bool(body.get("on", False))
    actions = {
        "teleop_start": operate.teleop_start,
        "teleop_start_rec": lambda: operate.teleop_start(record=True),
        "teleop_pause": operate.teleop_pause,
        "move2init": operate.move2init,
        "move2center": operate.move2center,
        "move2drop": lambda: operate.move2drop(body.get("colour")),
        "move_stop": operate.move_stop,
        "center_yaw": lambda: operate.set_center_yaw(body.get("value")),
        "after_stop": lambda: operate.set_after_stop(body.get("value")),
        "stop_tail": lambda: operate.set_stop_tail(on),
        "set_start": operate.set_start,
        "accurate": lambda: operate.set_accurate(on),
        "coil_reverse": lambda: operate.set_coil_reverse(on),
        "hand_follow": lambda: (monitor.call("hand_follow", on), "")[1],
        "hand_torque": lambda: operate.set_torque(on),
        "rec_start": operate.rec_start,
        "rec_stop": lambda: operate.rec_stop(colour=body.get("colour"), now=bool(body.get("now"))),
        "rec_save": lambda: operate.rec_save(body.get("labels") if isinstance(body.get("labels"), dict) else None),
        "rec_discard": operate.rec_discard,
    }
    if action not in actions:
        raise HTTPException(404)
    try:
        note = await asyncio.to_thread(actions[action])
    except ControlError as exc:
        raise HTTPException(409, str(exc))
    return {"note": note or "", "operate": operate.info()}


@app.post("/api/target/{action}")
async def target_control(action: str, request: Request):
    """Target panel: on, mode, auto, present, set, next."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    hand = body.get("hand_closed")
    hand = float(hand) if isinstance(hand, (int, float)) else None
    actions = {
        "on": lambda: target.set_enabled(bool(body.get("on")), recording=operate.rec == "recording"),
        "mode": lambda: target.set_mode(body.get("value")),
        "auto": lambda: target.set_auto(bool(body.get("on"))),
        "present": lambda: target.set_present(body.get("colours") if isinstance(body.get("colours"), list) else []),
        "set": lambda: target.set(body.get("colour"), hand),
        "next": lambda: target.next(hand),
    }
    if action not in actions:
        raise HTTPException(404)
    try:
        note = actions[action]()
    except TargetError as exc:
        raise HTTPException(409, str(exc))
    return {"note": note or "", "target": target.info()}


@app.post("/api/placement/{action}")
async def placement_control(action: str, request: Request):
    """Placement guide: set (mode, colour, where, surface, pose), skip, back, restart, click."""
    try:
        body = await request.json()
    except Exception:
        body = {}
    rec = operate.rec in ("recording", "review", "saving")
    actions = {
        "set": lambda: guide.set(recording=rec, **{k: body[k] for k in ("mode", "colour", "where", "surface", "pose") if k in body}),
        "skip": lambda: guide.skip(1),
        "back": lambda: guide.skip(-1),
        "restart": lambda: guide.restart(),
        "click": lambda: guide.click(body.get("u"), body.get("v")),
    }
    if action not in actions:
        raise HTTPException(404)
    if action in ("skip", "back", "restart") and rec:
        raise HTTPException(409, "Change the target only between recordings.")
    try:
        note = actions[action]()
    except (PlacementError, TypeError, ValueError) as exc:
        raise HTTPException(409, str(exc))
    return {"note": note or "", "placement": guide.info(operate.dataset or None)}


@app.get("/api/placement/static")
def placement_static():
    """The earlier sessions' grasp positions and the failed policy attempts, for the coverage map (does not change while APE runs)."""
    return guide.static()


@app.post("/api/franka/standard")
async def franka_standard():
    """Set the end-effector frame, stiffness frame and load back to franka_standard.json. Only while the arm is
    stopped: the reported hand pose jumps (by the offset that was wrong), and a controller that is holding the
    arm would follow that jump."""
    if not monitor or not monitor.ok:
        raise HTTPException(409, "ROS is not available.")
    if teleop.running or inference.running or mover.running or monitor.commands_flowing or monitor.moving:
        raise HTTPException(409, "Stop the launch first: nothing may drive the arm while its end-effector frame changes.")
    mode = (monitor.info()["robot"] or {}).get("mode")
    if mode not in ("user_stopped", "idle"):
        raise HTTPException(409, "Press the black stop button first. The reported hand pose jumps when the frame changes, "
                            "and the controller must not be holding the arm at that moment. Then press this button again.")
    try:
        done = await asyncio.to_thread(monitor.set_franka_standard)
    except ControlError as exc:
        raise HTTPException(409, str(exc))
    await asyncio.sleep(0.5)   # the next robot state carries the new values
    return {"set": done, "franka_config": monitor.franka_config(),
            "note": "Set: " + ", ".join(done) + ". Release the stop button and press Restart controller."}


def cue_state():
    """What the page's sound cues follow, 10 times per second (with the live data):
    teleop      "you can move now": arm teleop is active (the arm follows the glove; after the finger settle of
                Start teleop + recording or of a take-over, not at the press); in a hand-only launch (no arm teleop node)
                the hand following the glove. Never while a policy drives or during a smooth move to a pose
    rec         the recording state (recording -> anything else: the logger has stopped)
    tail        Stop was pressed and the tail is being recorded
    restart_in  seconds until the policy restarts (recovery mode), only once that time is fixed (after the save)"""
    try:
        if monitor and not monitor.ready("resume"):   # no arm teleop node: hand-only teleop, the hand is what follows
            tele = bool(monitor.hand_following)
        else:                                         # the fingers follow first (settle); only the arm counts
            tele = bool(monitor and monitor.teleop_running)
        if inference.running:   # the policy's commands look like teleop: only a take-over counts
            tele = tele and recovery.active and recovery.phase == "operator"
        restart_in, key = None, None
        if recovery.active and recovery.phase == "resuming" and recovery.resume_at is not None:
            restart_in, key = max(0.0, recovery.resume_at - time.time()), round(recovery.resume_at, 2)
        return {"teleop": tele, "rec": operate.rec, "tail": bool(operate.stop_at) and operate.rec == "recording",
                "restart_in": restart_in, "restart_key": key}
    except Exception:
        return None


@app.get("/api/live")
async def live_stream(request: Request):
    """Live arm and hand values for the data panels, 10 times per second."""
    async def gen():
        while not await request.is_disconnected():
            yield "data: " + json.dumps({**(monitor.live() if monitor else {}), "cues": cue_state()}) + "\n\n"
            await asyncio.sleep(0.1)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.get("/api/cam/{cam}.jpg")
def camera_frame(cam: str):
    if cam not in CAMERAS or not monitor:
        raise HTTPException(404)
    data = monitor.jpeg(cam, draw=_draw_tracking if cam == live.cam else None)
    if data is None:
        raise HTTPException(503, "No recent frame")
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})


@app.get("/api/hand_config")
def hand_config():
    return station.hand_config()


@app.post("/api/hand/recalibrate")
def hand_recalibrate():
    own = {p.pid for p in PROCS.values() if p.pid}
    if teleop.running or recording.running or external_launches(own) or (monitor and monitor.ready("hand_torque")):
        raise HTTPException(409, "Stop the teleop or recording launch first: the hand controller is still running.")
    try:
        target = station.recalibrate_at_next_start()
    except DataError as exc:
        raise HTTPException(409, str(exc))
    return {"note": f"Old calibration moved to {target}. The hand will calibrate itself at the next launch start: keep clear of it."}


@app.get("/api/datasets")
def datasets():
    return {"datasets": station.list_datasets(bg.info()), "job_running": job.running, "job_dataset": job.dataset,
            "background": bg.info(), "archive_host_set": bool(archive_settings()["host"]),
            "archive_require_hf": archive_settings()["require_hf_backup"]}


@app.post("/api/datasets/{dataset}/transfer")
def dataset_transfer(dataset: str):
    """Transfer new demos: once the background encoder has finished its current demo, archive_job.py encodes what is
    still missing, copies the archives and manifest.csv to the Training machine and verifies them there."""
    try:
        safe(dataset)
    except DataError as exc:
        raise HTTPException(400, str(exc))
    if not (station.raw / dataset).is_dir() and not (station.data / "archive" / dataset).is_dir():
        raise HTTPException(400, "This session has no recordings on this PC.")
    if job.dataset == "transfer " + dataset and job.running:
        raise HTTPException(409, "This session is being transferred right now.")
    bg.request_transfer(dataset)
    reason = _background_paused()
    return {"queued": True, "note": f"The transfer starts when {reason.replace('is running', 'stops').replace('is being recorded', 'is saved')}." if reason
            else "The transfer starts after the other job in card 3." if job.running else ""}


@app.post("/api/datasets/{dataset}/demos/{demo}/keep")
async def demo_keep(dataset: str, demo: str, request: Request):
    """Discard a demo (keep=discard in manifest.csv) or undo it (keep). A discarded demo is not encoded, copied or
    checked, and Clear deletes its raw file even if it never reached the Training machine. If it is already there,
    manifest.csv is sent again right away, so it is left out of dataset versions there too."""
    body = await request.json()
    value = str(body.get("keep") or "").strip().lower()
    if job.running and job.dataset == "clear " + dataset:
        raise HTTPException(409, "Clear is running on this session: try again when it has finished.")
    try:
        old = station.set_keep(dataset, demo, value)
    except DataError as exc:
        raise HTTPException(400, str(exc))
    st = station.archive_state(dataset, demo) or {}
    on_training = st.get("state") in ("verified", "cleared")
    if value == "discard":
        bg.cancel(dataset, demo)
    if on_training and old != value:
        bg.request_copy(dataset, demo)
    bg.wake()
    if value == "discard":
        note = ("Discarded. It is on the Training machine already: manifest.csv goes there next, so it is left out of "
                "dataset versions." if on_training else
                "Discarded: it is not copied, and Clear deletes its raw file." + (" Undo is possible until then." if st.get("state") != "cleared" else ""))
    else:
        note = "Kept again." + (" manifest.csv goes to the Training machine next." if on_training else " It is encoded and copied as usual.")
    return {"keep": value, "old": old, "note": note}


@app.post("/api/datasets/{dataset}/clear")
def dataset_clear(dataset: str):
    """Delete the local raw (and old processed) files of the demos whose files all match on the Training machine, and
    of discarded demos. archive_job.py compares the checksums again right before deleting; archives stay."""
    if job.running:
        raise HTTPException(409, "Another job is still running.")
    if inference.policy_on:
        raise HTTPException(409, "Stop the policy first.")
    if operate.rec in ("recording", "saving", "review"):
        raise HTTPException(409, "Save or discard the current demo first.")
    try:
        cmd = station.clear_command(dataset)
    except DataError as exc:
        raise HTTPException(400, str(exc))
    job.dataset = "clear " + dataset
    job.start(cmd, cwd=WORKSPACE)
    return job.info()


@app.post("/api/job/stop")
def job_stop():
    job.stop(grace=8)
    return job.info()


@app.get("/api/demo/{dataset}/{demo}/meta")
def demo_meta(dataset: str, demo: str):
    try:
        return station.demo_meta(dataset, demo)
    except DataError as exc:
        raise HTTPException(404, str(exc))


@app.get("/api/demo/{dataset}/{demo}/frame/{index}.jpg")
def demo_frame(dataset: str, demo: str, index: int):
    try:
        data = station.demo_frame(dataset, demo, index)
    except DataError as exc:
        raise HTTPException(404, str(exc))
    return Response(data, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})


@app.get("/api/demo/{dataset}/{demo}/trajectory.png")
def demo_plot(dataset: str, demo: str):
    try:
        f = station.previews / safe(dataset) / safe(demo) / "trajectory.png"
    except DataError as exc:
        raise HTTPException(404, str(exc))
    if not f.is_file():
        raise HTTPException(404)
    return FileResponse(f)


@app.get("/api/terms")
async def terms_stream(request: Request):
    """All terminal outputs in one stream (browsers allow only a few open connections per site)."""
    async def gen():
        seqs = {name: 0 for name in PROCS}
        idle = 0
        while not await request.is_disconnected():
            sent = False
            for name, proc in PROCS.items():
                chunks = proc.read_since(seqs[name])
                if chunks:
                    seqs[name] = chunks[-1][0]
                    payload = base64.b64encode(b"".join(d for _, d in chunks)).decode()
                    yield f"event: {name}\ndata: {payload}\n\n"
                    sent = True
            idle = 0 if sent else idle + 1
            if idle and idle % 200 == 0:
                yield ": keepalive\n\n"
            await asyncio.sleep(0.05)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


@app.post("/api/{name}/stop")
async def proc_stop(name: str, request: Request):
    if name == "nuc":
        await asyncio.to_thread(nuc.stop_controller)
        return nuc.info()
    if name not in ("teleop", "recording"):
        raise HTTPException(404)
    if name == "recording":
        try:
            body = await request.json()
        except Exception:
            body = {}
        why = _logger_saving()
        if why and not (isinstance(body, dict) and body.get("force")):
            raise HTTPException(409, why)
    PROCS[name].stop()
    return PROCS[name].info()


@app.post("/api/nuc/password")
async def nuc_password(request: Request):
    """The password box: passed on to ssh's prompt, never stored or logged."""
    body = await request.json()
    password = str(body.get("password", ""))
    if not password or "\n" in password or "\r" in password:
        raise HTTPException(400, "Type the NUC password first.")
    try:
        nuc.submit_password(password)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    return nuc.info()


@app.post("/api/nuc/{action}")
def nuc_action(action: str):
    try:
        if action == "start":
            if monitor and monitor.commands_flowing:
                raise RuntimeError(("The policy" if inference.running else "Teleop") + " is still sending arm commands. "
                                   + ("Stop the policy" if inference.running else "Pause teleop") + " first, so the arm does not jump when the controller starts.")
            nuc.start_controller()
        elif action == "connect":
            if nuc.running:
                raise RuntimeError("Already connected")
            nuc.connect(auto=False)
        elif action == "stop":
            nuc.stop_controller()
        elif action == "restart":
            robot = monitor.info()["robot"] if monitor else None
            if robot and robot["mode"] == "user_stopped":
                raise RuntimeError("The black stop button is still pressed. Release it fully first, then restart.")
            note = ""
            if inference.running and monitor and (inference.policy_on or inference.init == "moving" or monitor.commands_flowing):
                monitor.policy_command("stop")
                end = time.time() + 3.0
                while time.time() < end and monitor.commands_flowing:
                    time.sleep(0.1)
                if monitor.commands_flowing:
                    raise RuntimeError("The policy is still sending arm commands. Stop the policy first.")
                threading.Thread(target=_relax_after_policy, daemon=True).start()
            elif monitor and (monitor.commands_flowing or monitor.hand_following):
                # the restart must never happen while teleop still sends arm targets: pause it first
                try:
                    if operate.rec == "recording":
                        note = operate.rec_stop_no_return()
                    else:
                        operate.teleop_pause()
                except ControlError as exc:
                    raise RuntimeError(f"Teleop could not be paused, so the controller was not restarted: {exc}")
                end = time.time() + 3.0
                while time.time() < end and monitor.commands_flowing:
                    time.sleep(0.1)
                if monitor.commands_flowing:
                    raise RuntimeError("Teleop is still sending arm commands. Pause teleop first.")
            nuc.restart_controller()
        elif action == "disconnect":
            if nuc.state in ("launching", "running"):
                raise RuntimeError("Stop the controller first, then disconnect.")
            nuc.stop(grace=3)
        else:
            raise HTTPException(404)
    except RuntimeError as exc:
        raise HTTPException(409, str(exc))
    return nuc.info()


@app.post("/api/term/{name}/input")
async def term_input(name: str, request: Request):
    if name != "nuc":
        raise HTTPException(403, "Only the NUC terminal accepts typing.")
    body = await request.json()
    nuc.write(str(body.get("data", "")).encode())
    return {}


@app.post("/api/term/{name}/resize")
async def term_resize(name: str, request: Request):
    body = await request.json()
    rows, cols = int(body.get("rows", 40)), int(body.get("cols", 160))
    if name in PROCS and 5 <= rows <= 300 and 20 <= cols <= 500:
        PROCS[name].resize(rows, cols)
    return {}


@app.get("/api/term/{name}/stream")
async def term_stream(name: str, request: Request):
    if name not in PROCS:
        raise HTTPException(404)
    proc = PROCS[name]

    async def gen():
        seq = 0
        idle = 0
        while not await request.is_disconnected():
            chunks = proc.read_since(seq)
            if chunks:
                seq = chunks[-1][0]
                payload = base64.b64encode(b"".join(d for _, d in chunks)).decode()
                yield f"data: {payload}\n\n"
                idle = 0
            else:
                idle += 1
                if idle % 100 == 0:
                    yield ": keepalive\n\n"
            await asyncio.sleep(0.05 if name == "nuc" else 0.15)

    return StreamingResponse(gen(), media_type="text/event-stream", headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1", help="0.0.0.0 lets other devices on the network open (and control!) the page")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    print(f"\n  APE UI: http://{'localhost' if args.host == '127.0.0.1' else args.host}:{args.port}\n", flush=True)
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="critical", timeout_graceful_shutdown=3)
    except KeyboardInterrupt:
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C must not cut the cleanup short
        cleanup()
        print("Dashboard stopped.", flush=True)
        os._exit(0)  # skip interpreter teardown: the ROS reader thread would abort there


if __name__ == "__main__":
    main()
