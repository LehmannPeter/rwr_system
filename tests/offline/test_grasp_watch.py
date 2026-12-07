"""Failed-grasp check (src/common/grasp_watch.py) and the inference node's move back to the start pose.

Needs no ROS and no robot: python -m pytest -q tests/offline/test_grasp_watch.py (from the repo root, with numpy and
scipy). The node test loads experiments/model_inference_node.py with stand-ins for ROS, torch and srl_il and drives
its policy step by hand against an arm that follows its commands with a 0.5 s lag.
"""
import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "common"))
import grasp_watch as G  # noqa: E402

OPEN_FLEX, CLOSED_FLEX = 0.10, 0.60


def closing(w, steps, current, flex=CLOSED_FLEX):
    """One hand closing of `steps` policy steps; current: mA per step (a number, a list, or None). Returns the outcome."""
    values = current if isinstance(current, list) else [current] * steps
    w.step(OPEN_FLEX, 100.0)
    out = [w.step(flex, values[i]) for i in range(steps)]
    assert all(o is None for o in out)
    return w.step(OPEN_FLEX, values[-1])


def test_held_and_failed_closings():
    w = G.GraspWatch(3)
    assert closing(w, 20, 900.0) == "held" and w.streak == 0
    assert closing(w, 20, 130.0) == "failed" and w.streak == 1
    assert closing(w, 20, -900.0) == "held" and w.streak == 0            # the sign of the current does not matter
    assert closing(w, 20, [900.0] * 4 + [130.0] * 16) == "failed"        # too short to be a held cube
    assert closing(w, 30, [900.0] * 10 + [130.0] * 20) == "failed"       # held, then lost on the way
    assert closing(w, 30, [900.0] * 24 + [130.0] * 6) == "held"          # the current drops just before the opening
    assert w.counts == {"held": 3, "failed": 3, "unknown": 0}


def test_due_after_fails_in_a_row_only():
    w = G.GraspWatch(3)
    for _ in range(2):
        closing(w, 15, 130.0)
    assert not w.due
    closing(w, 15, 900.0)                 # a held cube ends the row
    for _ in range(2):
        closing(w, 15, 130.0)
    assert w.streak == 2 and not w.due
    closing(w, 15, 130.0)
    assert w.due
    w.clear_streak()
    assert not w.due and w.streak == 0
    off = G.GraspWatch(0)
    for _ in range(10):
        closing(off, 15, 130.0)
    assert off.streak == 10 and not off.due   # 0 = never


def test_missing_current_never_counts_as_failed():
    w = G.GraspWatch(2)
    closing(w, 15, 130.0)
    assert closing(w, 15, None) == "unknown" and w.streak == 1            # neither failed nor a good grasp
    assert closing(w, 20, [None] * 12 + [130.0] * 8) == "unknown"         # known for less than half of the closing
    assert not w.due
    assert closing(w, 20, [None] * 8 + [900.0] * 12) == "held"


def test_hysteresis_and_a_run_that_starts_closed():
    w = G.GraspWatch(1)
    assert w.step(0.50, 130.0) is None        # the run starts with the hand closed (limp from the last run)
    for _ in range(5):
        assert w.step(0.50, 130.0) is None
    assert w.step(OPEN_FLEX, 130.0) is None and w.streak == 0   # that opening is not an attempt
    for flex in (0.30, 0.35, 0.30, 0.27):     # between OPEN and CLOSED: not a closing
        assert w.step(flex, 130.0) is None
    assert w.step(0.40, 130.0) is None
    for flex in (0.30, 0.27, 0.30):           # closed until below OPEN
        assert w.step(flex, 130.0) is None
    assert w.step(0.25, 130.0) == "failed" and w.due
    w.reset()
    assert w.closed is None and w.streak == 0 and w.counts["failed"] == 1


def test_step_toward_limits_the_command():
    cur = np.array([0.40, 0.10, 0.25, *Rotation.from_euler("xyz", [180, 0, 40], degrees=True).as_quat()])
    tgt = np.array([0.45, -0.05, 0.40, *Rotation.from_euler("xyz", [180, 0, 0], degrees=True).as_quat()])
    pose, dist, angle = G.step_toward(cur, tgt, 0.05, 0.15)
    assert dist == pytest.approx(np.linalg.norm(tgt[:3] - cur[:3])) and angle == pytest.approx(np.deg2rad(40), abs=1e-6)
    assert np.linalg.norm(pose[:3] - cur[:3]) == pytest.approx(0.05)
    assert np.allclose(np.cross(pose[:3] - cur[:3], tgt[:3] - cur[:3]), 0, atol=1e-9)     # straight towards the target
    turned = (Rotation.from_quat(pose[3:]) * Rotation.from_quat(cur[3:]).inv()).magnitude()
    assert turned == pytest.approx(0.15) and np.linalg.norm(pose[3:]) == pytest.approx(1.0)
    left = (Rotation.from_quat(tgt[3:]) * Rotation.from_quat(pose[3:]).inv()).magnitude()
    assert left == pytest.approx(np.deg2rad(40) - 0.15, abs=1e-6)
    near = cur.copy(); near[:3] = tgt[:3] - [0.01, 0, 0]; near[3:] = tgt[3:]
    pose, dist, angle = G.step_toward(near, tgt, 0.05, 0.15)
    assert np.allclose(pose[:3], tgt[:3]) and dist == pytest.approx(0.01) and angle == pytest.approx(0, abs=1e-6)


# -- the inference node -----------------------------------------------------------------------------------------------
class Pub:
    def __init__(self):
        self.sent = []

    def publish(self, msg):
        self.sent.append(msg)

    def get_subscription_count(self):
        return 1


class Log:
    def __init__(self):
        self.lines = []

    def info(self, text, **_):
        self.lines.append(text)

    warn = error = warning = info


@pytest.fixture(scope="module")
def node_module():
    """model_inference_node.py with stand-ins for everything this machine does not have."""
    saved = dict(sys.modules)

    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class Node:
        pass

    class Msg:
        def __init__(self, **kw):
            self.__dict__.update(kw)

    def pose_stamped():
        v = types.SimpleNamespace
        return v(pose=v(position=v(x=0.0, y=0.0, z=0.0), orientation=v(x=0.0, y=0.0, z=0.0, w=1.0)), header=v(stamp=None, frame_id=""))

    mod("rclpy", try_shutdown=lambda: None, init=lambda **k: None, time=types.SimpleNamespace(Time=object))
    mod("rclpy.node", Node=Node)
    mod("rclpy.callback_groups", MutuallyExclusiveCallbackGroup=object)
    mod("rclpy.executors", ExternalShutdownException=Exception, MultiThreadedExecutor=object)
    mod("rclpy.qos", QoSProfile=object, DurabilityPolicy=object, ReliabilityPolicy=object, HistoryPolicy=object)
    mod("std_msgs"); mod("std_msgs.msg", Float32MultiArray=Msg, String=Msg)
    mod("geometry_msgs"); mod("geometry_msgs.msg", PoseStamped=pose_stamped)
    mod("sensor_msgs"); mod("sensor_msgs.msg", Image=Msg)
    mod("cv_bridge", CvBridge=object)
    for name in ("cv2", "torch", "h5py"):
        if name not in sys.modules:
            try:
                __import__(name)
            except ImportError:
                mod(name)
    mod("srl_il"); mod("srl_il.export"); mod("srl_il.export.policy", get_policy_from_ckpt=lambda path: None)
    mod("faive_system"); mod("faive_system.src")
    common = mod("faive_system.src.common")
    common.task_command = types.SimpleNamespace(DATAKEY="task_onehot", COLOURS=("red", "blue", "yellow"), TOPIC="/task_description")
    sys.modules["faive_system.src.common.task_command"] = common.task_command
    mod("faive_system.src.common.ros_utils", numpy_to_float32_multiarray=lambda a: Msg(data=np.asarray(a, dtype=np.float32)),
        float32_multiarray_to_numpy=lambda m: np.asarray(m.data, dtype=np.float32))
    sys.modules["faive_system.src.common.grasp_watch"] = G
    spec = importlib.util.spec_from_file_location("model_inference_node_under_test", REPO / "experiments" / "model_inference_node.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    yield module
    sys.modules.clear()
    sys.modules.update(saved)


START = np.array([0.45, 0.00, 0.40, *Rotation.from_euler("xyz", [180, 0, 0], degrees=True).as_quat()])


class Rig:
    """The node's failed-grasp part with a simulated arm: first-order lag of 0.5 s behind the last command."""

    def __init__(self, M, monkeypatch, fails=3, pose=None):
        self.M, self.now = M, 100.0
        monkeypatch.setattr(M.time, "monotonic", lambda: self.now)
        n = self.n = object.__new__(M.PolicyPlayerAgent)
        n.grasp_return_cfg = dict(M.GRASP_RETURN)
        n.grasp_watch = G.GraspWatch(fails)
        n.grasp_return_deadline = n.grasp_return_started = None
        n.grasp_returns, n.thumb_current = [], None
        n.arm_init_target, n.arm_command_frame = START.copy(), "world"
        n.hand_open_pose = np.full(17, 0.1, dtype=np.float32)
        n.lock = M.Lock()
        self.pose = np.array(pose if pose is not None else [0.55, 0.20, 0.25, *Rotation.from_euler("xyz", [180, 10, 35], degrees=True).as_quat()])
        self.cmd = None
        n.obs_values, n.obs_stamps, n.arm_observation_frames = {"qpos_arm": self.pose.copy()}, {"qpos_arm": "t"}, {"qpos_arm": "world"}
        self.stale = False
        n.observation_problems = lambda stamps: ["qpos_arm age 0.900 s"] if self.stale else []
        n.action_pubs = {"actions_arm": Pub(), "actions_hand": Pub()}
        n.control_pubs = {"actions_arm": Pub(), "actions_hand": Pub()}
        self.log = Log()
        n.get_logger = lambda: self.log
        n.get_clock = lambda: types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: self.now))
        self.resets = 0
        n.policy = types.SimpleNamespace(reset_policy=self._reset)
        n.policy_stamp, n.task_running_colour, n.log_file, n.step_idx, n.running_policy = "old", "red", None, 7, True

    def _reset(self):
        self.resets += 1

    def policy_step(self, flex, thumb):
        """What run_policy_cb does after a published step."""
        self.n.thumb_current = None if thumb is None else (thumb, self.now)
        self.n.grasp_check({"actions_hand": np.full(17, flex), "actions_arm": self.pose})
        self.now += 0.1

    def fail_once(self):
        self.policy_step(OPEN_FLEX, 120.0)
        for _ in range(12):
            self.policy_step(CLOSED_FLEX, 120.0)
        self.policy_step(OPEN_FLEX, 120.0)

    def return_step(self):
        """One 0.1 s timer step during the move, then the arm follows its newest command."""
        sent = len(self.n.control_pubs["actions_arm"].sent)
        self.n.run_grasp_return()
        arm = self.n.control_pubs["actions_arm"].sent
        if len(arm) > sent:
            p, o = arm[-1].pose.position, arm[-1].pose.orientation
            self.cmd = np.array([p.x, p.y, p.z, o.x, o.y, o.z, o.w])
        if self.cmd is not None:
            a = 1.0 - np.exp(-0.1 / 0.5)
            self.pose[:3] += a * (self.cmd[:3] - self.pose[:3])
            r = Rotation.from_quat(self.pose[3:])
            self.pose[3:] = (Rotation.from_rotvec(a * (Rotation.from_quat(self.cmd[3:]) * r.inv()).as_rotvec()) * r).as_quat()
        self.n.obs_values["qpos_arm"] = self.pose.copy()
        self.now += 0.1


def test_node_goes_back_after_three_failed_grasps(node_module, monkeypatch):
    r = Rig(node_module, monkeypatch)
    r.fail_once(); r.fail_once()
    assert r.n.grasp_return_deadline is None and r.n.control_pubs["actions_arm"].sent == []
    r.fail_once()
    assert r.n.grasp_return_deadline is not None and r.n.grasp_returns == [7]
    assert any("3 failed grasps in a row. Moving back to the start pose." in line for line in r.log.lines)
    far = np.linalg.norm(r.pose[:3] - START[:3])
    assert far > 0.25
    steps, leads = 0, []
    while r.n.grasp_return_deadline is not None and steps < 200:
        before = r.pose.copy()
        r.return_step()
        steps += 1
        if r.cmd is not None:
            leads.append((np.linalg.norm(r.cmd[:3] - before[:3]), (Rotation.from_quat(r.cmd[3:]) * Rotation.from_quat(before[3:]).inv()).magnitude()))
    took = steps * 0.1
    assert max(l[0] for l in leads) <= 0.05 + 1e-9 and max(l[1] for l in leads) <= 0.15 + 1e-9   # never further ahead of the arm
    assert np.linalg.norm(r.pose[:3] - START[:3]) <= 0.02 + 1e-9
    assert (Rotation.from_quat(START[3:]) * Rotation.from_quat(r.pose[3:]).inv()).magnitude() <= 0.15 + 1e-9
    assert took < node_module.GRASP_RETURN["timeout_s"], took
    print(f"\nmove back: {far * 100:.0f} cm in {took:.1f} s with a 0.5 s arm lag")
    hand = r.n.control_pubs["actions_hand"].sent
    assert len(hand) == len(r.n.control_pubs["actions_arm"].sent) and np.allclose(hand[-1].data, 0.1)   # hand open on the way
    assert r.resets == 1 and r.n.policy_stamp is None and r.n.task_running_colour is None   # the policy plans afresh
    assert r.n.running_policy and r.n.grasp_watch.streak == 0
    assert any("back at the start pose" in line and "The policy continues." in line for line in r.log.lines)
    r.fail_once(); r.fail_once()
    assert r.n.grasp_return_deadline is None   # the row starts again after a move back
    r.fail_once()
    assert r.n.grasp_return_deadline is not None and len(r.n.grasp_returns) == 2


def test_node_hands_back_when_it_cannot_move(node_module, monkeypatch):
    # an arm that does not follow: the move ends after the time limit and the policy continues
    r = Rig(node_module, monkeypatch, fails=2)
    r.fail_once(); r.fail_once()
    assert r.n.grasp_return_deadline is not None
    steps = 0
    while r.n.grasp_return_deadline is not None and steps < 200:
        r.n.run_grasp_return()
        r.now += 0.1
        steps += 1
    assert steps * 0.1 == pytest.approx(node_module.GRASP_RETURN["timeout_s"], abs=0.2) and r.resets == 1
    assert any("not reached within" in line for line in r.log.lines)
    # no fresh arm pose: no command at all, the policy gets the arm back at once (it pauses on the same condition)
    r = Rig(node_module, monkeypatch, fails=2)
    r.fail_once(); r.fail_once()
    r.stale = True
    r.n.run_grasp_return()
    assert r.n.grasp_return_deadline is None and r.n.control_pubs["actions_arm"].sent == [] and r.resets == 1
    # Stop during the move (the command handler clears the deadline): the next step sends nothing
    r = Rig(node_module, monkeypatch, fails=2)
    r.fail_once(); r.fail_once()
    r.n.grasp_return_deadline = None
    r.n.run_grasp_return()
    assert r.n.control_pubs["actions_arm"].sent == [] and r.resets == 0


def test_node_ignores_grasps_without_fresh_current(node_module, monkeypatch):
    r = Rig(node_module, monkeypatch, fails=2)
    for _ in range(4):   # no motor current at all
        r.policy_step(OPEN_FLEX, None)
        for _ in range(12):
            r.policy_step(CLOSED_FLEX, None)
        r.policy_step(OPEN_FLEX, None)
    assert r.n.grasp_return_deadline is None and r.n.grasp_watch.counts["unknown"] == 4
    # a current that stopped arriving 2 s ago is not used either
    r.n.thumb_current = (120.0, r.now - 2.0)
    for flex in [OPEN_FLEX] + [CLOSED_FLEX] * 12 + [OPEN_FLEX]:
        r.n.grasp_check({"actions_hand": np.full(17, flex)})
    assert r.n.grasp_watch.counts["unknown"] == 5 and r.n.grasp_return_deadline is None
