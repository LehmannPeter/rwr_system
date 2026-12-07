#!/bin/env python3
"""
Usage:
ros2 topic pub /model_inference_command std_msgs/msg/String "{data: 'stop'}"

This node is data-driven from the inference config yaml (see
experiments/cfgs/inference_config_*.yaml). The config declares:
  - camera_topics / camera_names   : the camera streams to subscribe to
  - observations                   : model obs key -> ros topic to read it from
  - actions                        : model action key -> {topic} (hardware destination)
Keys containing "arm" are treated as a 7-dim arm pose (PoseStamped:
position + quaternion); keys containing "hand" as a Float32MultiArray of
joint angles. Single- vs dual-arm is just how many entries the dicts have,
so the same node handles both unimanual and bimanual policies.

Colour switch (since 2026-12-04): with red_policy_ckpt_path set, a second policy is loaded next to policy_ckpt_path.
"start red" runs it, "start" runs the policy of policy_ckpt_path as always. The node does not decide which one: APE
looks at the workspace camera at Start policy and sends "start red" for a red cube (ape_ui/colour_switch.py). Both
policies must use the same inference config, and neither may take the target-colour command.

Failed-grasp check (since 2026-12-07, off by default): with grasp_fail_reset:=N (N > 0, live, allow_arm_init and
arm_init_pose set) the node counts failed grasps while the policy runs (src/common/grasp_watch.py: a hand closing
during which the thumb motor never drew the current of a held cube). After N in a row it pauses the policy, opens the
hand, moves the arm to arm_init_pose, drops the policy's plans and lets the policy continue. The policy stays
"started" throughout: nothing is stopped, and a Stop command ends the move too.
"""
import time
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from std_msgs.msg import Float32MultiArray
from std_msgs.msg import String as ROSString
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import Image
from copy import deepcopy
from cv_bridge import CvBridge
from threading import Lock
from functools import partial
import cv2
from scipy.spatial.transform import Rotation

import torch
import yaml

from faive_system.src.common.ros_utils import numpy_to_float32_multiarray, float32_multiarray_to_numpy
from faive_system.src.common import task_command
from faive_system.src.common.grasp_watch import GraspWatch, THUMB_JOINT, step_toward
from srl_il.export.policy import get_policy_from_ckpt
from rclpy.qos import QoSProfile, DurabilityPolicy, ReliabilityPolicy, HistoryPolicy

import h5py

# Failed-grasp check: the move back to the start pose. Each step commands a pose at most this far from the measured one
# (the running policies command 5.5 cm / 0.17 rad ahead of the arm at the median, 14 cm / 0.32 rad at the 90th
# percentile: 395 robot runs up to 2026-12-07), until the arm is within the tolerance or the time is up; then the
# policy continues from wherever the arm is. Override in the inference config under grasp_fail_return.
GRASP_RETURN = {"lead_m": 0.05, "lead_rad": 0.15, "reach_m": 0.02, "reach_rad": 0.15, "timeout_s": 6.0, "current_max_age_s": 0.5}

# An arm action's quaternion is rescaled to length 1 before it is sent. The temporal ensembling averages the predicted
# chunks number by number, and an average of unit quaternions is a little shorter than 1 (more so the more the chunks
# disagree), so a strict length check threw away 5-10 % of all arm actions (measured in the evaluated runs of
# 2026-11-25) and every rejection reset the policy. Only a quaternion far from length 1 is still rejected: 0.9 means
# averaged predictions about 100 degrees apart, or a broken output.
QUAT_NORM_RANGE = (0.9, 1.1)


class ClockOffset:
    """How far the clock that stamps a topic runs ahead of this PC's clock (seconds; negative = behind), measured
    from the messages themselves: the median of (header stamp - arrival time) over the last SAMPLES messages.
    The arm state is stamped by the NUC, whose clock is not synced with this PC's: about 1 ms ahead on 2026-11-25,
    59 ms on 2026-12-03, when the fixed -0.05 s allowance was exceeded and steps were skipped again. Ages corrected
    with it are the time since arrival (the network delay drops out), so a stalled publisher still goes stale."""
    SAMPLES = 150    # about 5 s of arm states (30 per second)
    MIN_SAMPLES = 5  # no correction before this many messages
    MAX_S = 1.0      # a larger gap is not corrected: something else is wrong, and the age check should say so

    def __init__(self):
        from collections import deque
        self._gaps = deque(maxlen=self.SAMPLES)
        self.value = 0.0   # what ages are corrected with
        self.measured = None   # the median, also when it is too large to be used

    def add(self, stamp_s, arrival_s):
        self._gaps.append(stamp_s - arrival_s)
        if len(self._gaps) >= self.MIN_SAMPLES:
            self.measured = float(np.median(self._gaps))
            self.value = self.measured if abs(self.measured) <= self.MAX_S else 0.0


def training_config(ckpt_path):
    """The run's config.yaml (next to the checkpoint or one folder up, as get_policy_from_ckpt finds it), or {}."""
    folder = os.path.dirname(ckpt_path)
    for path in (os.path.join(folder, "config.yaml"), os.path.join(os.path.dirname(folder), "config.yaml")):
        if os.path.exists(path):
            with open(path) as f:
                return yaml.safe_load(f) or {}
    return {}


# The target-colour command (bonus subtask) is published about 5 times per second; an older one means the
# publisher (APE) stopped or the feature was switched off there, and the policy pauses.
TASK_COMMAND_MAX_AGE_S = 1.0


def unit_pose(action):
    """The arm action [x, y, z, qx, qy, qz, qw] with its quaternion rescaled to length 1, or None if the quaternion's
    length is outside QUAT_NORM_RANGE (or the action is not 7 finite numbers)."""
    action = np.asarray(action, dtype=np.float64)
    if action.shape != (7,) or not np.isfinite(action).all():
        return None
    norm = np.linalg.norm(action[3:])
    if not QUAT_NORM_RANGE[0] <= norm <= QUAT_NORM_RANGE[1]:
        return None
    return np.concatenate([action[:3], action[3:] / norm])
import os

class CameraListener(Node):
    def __init__(self, camera_topic, name, node):
        self.camera_topic = camera_topic
        self.lock = Lock()
        self.image = None
        self.image_stamp = None
        self.name = name
        self.im_subscriber = node.create_subscription(
            Image, self.camera_topic, self.recv_im,
            QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, durability=DurabilityPolicy.VOLATILE),
            callback_group=node.observation_callbacks,
        )

    def recv_im(self, msg: Image):
        with self.lock:
            self.image = msg
            self.image_stamp = msg.header.stamp

    def get_im(self):
        with self.lock:
            return deepcopy(self.image), self.image_stamp


class PolicyPlayerAgent(Node):
    @staticmethod
    def _is_arm_key(key):
        """Arm keys carry a 7-dim PoseStamped; hand keys a Float32MultiArray."""
        return "arm" in key

    def __init__(self):
        super().__init__("policy_publisher")

        # --- Declare and get parameters ---
        self.declare_parameter("policy_ckpt_path", "")   # assume the policy ckpt is saved with its config
        self.declare_parameter("red_policy_ckpt_path", "")   # optional: a second policy, run by "start red" (colour switch)
        self.declare_parameter("hand_qpos_dim", 17)
        self.declare_parameter("preview", False)
        self.declare_parameter("allow_arm_init", False)
        self.declare_parameter("arm_init_pose", "")
        self.preview = self.get_parameter("preview").value
        self.allow_arm_init = self.get_parameter("allow_arm_init").value and not self.preview
        arm_init_pose = self.get_parameter("arm_init_pose").value
        self.arm_init_target = None
        if self.allow_arm_init and arm_init_pose:
            target = np.asarray(yaml.safe_load(arm_init_pose), dtype=np.float64)
            if target.shape != (7,) or not np.isfinite(target).all() or not np.isclose(
                np.linalg.norm(target[3:]), 1.0, atol=0.001
            ):
                raise ValueError("arm_init_pose must be [x, y, z, qx, qy, qz, qw] with a unit quaternion")
            self.arm_init_target = target
        self.declare_parameter("logfile_root", "")      # root directory for logging
        # False: the log keeps actions, arm and hand states and debug values, but not the camera images (about 1.4 GB per
        # minute with them). APE's teleop recovery mode sets it, because the Robot PC's disk fills up during long sittings.
        self.declare_parameter("log_images", True)

        self.declare_parameter("grasp_fail_reset", 0)   # failed grasps in a row before the arm goes back to arm_init_pose; 0 = off
        self.declare_parameter("inference_cfg_file", "")
        self.policy_ckpt_path = self.get_parameter("policy_ckpt_path").value
        self.red_policy_ckpt_path = self.get_parameter("red_policy_ckpt_path").value
        self.hand_qpos_dim = self.get_parameter("hand_qpos_dim").value
        self.logfile_root = self.get_parameter("logfile_root").value
        self.log_images = bool(self.get_parameter("log_images").value)

        self.control_freq_hz = 10
        self.max_observation_age = 2.0 / self.control_freq_hz

        # --- Load the inference config (cameras / observation / action mapping) ---
        self.inference_cfg_file = self.get_parameter("inference_cfg_file").value
        if self.inference_cfg_file == "":
            raise RuntimeError("inference_cfg_file parameter is required")
        with open(self.inference_cfg_file, "r") as f:
            inference_config = yaml.safe_load(f)
        self.rgb_process_dict = inference_config.get("rgb_process_dict", {}) or {}
        self.resize_image_size = tuple(inference_config.get("rgb_resize_size", [224, 224]))
        self.hand_qpos_dim = inference_config.get("hand_qpos_dim", self.hand_qpos_dim)
        camera_topics = inference_config["camera_topics"]
        camera_names = inference_config["camera_names"]
        self.observations_cfg = inference_config["observations"]  # obs_key -> ros topic
        self.actions_cfg = inference_config["actions"]
        self.arm_command_frame = inference_config.get("arm_command_frame")
        self.grasp_return_cfg = {**GRASP_RETURN, **{k: float(v) for k, v in (inference_config.get("grasp_fail_return") or {}).items() if k in GRASP_RETURN}}
        open_pose = inference_config.get("hand_open_pose")
        self.hand_open_pose = np.asarray(open_pose, dtype=np.float32) if open_pose and len(open_pose) == self.hand_qpos_dim else None

        self.lock = Lock()
        self.observation_callbacks = MutuallyExclusiveCallbackGroup()

        # Relay only messages generated by this node. External messages sent
        # to the observable policy topics cannot pass through to the robot.
        self.action_pubs = {}
        self.control_pubs = {}
        # One message per policy step, also in preview: [time the step took (ms), age of the oldest
        # observation when the step was finished (ms), the allowed age (ms), 1 if the model ran in this
        # step (else the action came from a stored plan), 1 if the action was published]. APE shows it.
        self.timing_pub = self.create_publisher(Float32MultiArray, "/policy_inference/timing", 10)
        for key, spec in self.actions_cfg.items():
            msg_type = PoseStamped if self._is_arm_key(key) else Float32MultiArray
            self.action_pubs[key] = self.create_publisher(msg_type, f"/policy_inference/{key}", 10)
            if not self.preview:
                self.control_pubs[key] = self.create_publisher(msg_type, spec["topic"], 1)

        # --- Observation subscribers + latest-value buffers (one per obs key) ---
        self.obs_values = {key: None for key in self.observations_cfg}
        self.obs_stamps = {key: None for key in self.observations_cfg}
        self.clock_offsets = {key: ClockOffset() for key in self.observations_cfg if self._is_arm_key(key)}   # stamped elsewhere (NUC)
        self.clock_offset_logged = {}
        self.arm_observation_frames = {}
        self.obs_subs = {}
        for key, topic in self.observations_cfg.items():
            if self._is_arm_key(key):
                self.obs_subs[key] = self.create_subscription(
                    PoseStamped, topic, partial(self.arm_obs_callback, key=key), 10,
                    callback_group=self.observation_callbacks,
                )
            else:
                self.obs_subs[key] = self.create_subscription(
                    Float32MultiArray, topic, partial(self.hand_obs_callback, key=key), 10,
                    callback_group=self.observation_callbacks,
                )

        # --- Camera listeners ---
        self.camera_listeners = [
            CameraListener(camera_topic, camera_name, self)
            for camera_topic, camera_name in zip(camera_topics, camera_names)
        ]
        self.image_keys = set(camera_names)   # left out of the log when log_images is false

        # --- Utils ---
        self.bridge = CvBridge()

        # --- Load policy (and the red policy of the colour switch) ---
        print(f"About to load policy")
        # name -> (checkpoint path, policy); "" is the policy of policy_ckpt_path, run by a plain "start"
        self.policies = {"": (self.policy_ckpt_path, get_policy_from_ckpt(self.policy_ckpt_path))}
        if self.red_policy_ckpt_path:
            for path in (self.policy_ckpt_path, self.red_policy_ckpt_path):
                if (training_config(path).get("task_command") or {}).get("enabled"):
                    raise RuntimeError(f"The colour switch cannot use {path}: it was trained with the target-colour command.")
            print(f"About to load the red policy of the colour switch")
            self.policies["red"] = (self.red_policy_ckpt_path, get_policy_from_ckpt(self.red_policy_ckpt_path))
        for _, policy in self.policies.values():
            policy.reset_policy()
        self.active = ""   # which of self.policies runs (or ran last)
        self.active_ckpt_path, self.policy = self.policies[""]

        # --- Target-colour command (bonus subtask): only when the policy was trained with it ---
        # rwr_il writes task_command (enabled, datakey, classes) into the run's config.yaml; policies without it
        # never see the command and the node behaves as before.
        cmd_cfg = (training_config(self.policy_ckpt_path).get("task_command") or {})
        self.task_enabled = bool(cmd_cfg.get("enabled"))
        self.task_key = cmd_cfg.get("datakey", task_command.DATAKEY)
        self.task_classes = tuple(cmd_cfg.get("classes") or task_command.COLOURS)
        self.task_text = None      # last text received
        self.task_colour = None    # the colour it names, or None
        self.task_time = None      # when it arrived (node clock)
        self.task_running_colour = None   # the colour the running policy's current plans were made for
        if self.task_enabled:
            topic = inference_config.get("task_command_topic", task_command.TOPIC)
            self.task_sub = self.create_subscription(
                ROSString, topic, self.task_command_callback, 10, callback_group=self.observation_callbacks,
            )
            self.get_logger().info(
                f"This policy takes a target-colour command: listening on {topic}, classes {list(self.task_classes)}, "
                f"input '{self.task_key}'. It pauses while no command arrives."
            )

        # --- State variables ---
        self.running_policy = False
        self.log_file = None
        self.log_filename = None
        self.step_idx = 0
        self.policy_stamp = None
        self.arm_init_deadline = None
        self.arm_init_settled_at = None
        self.arm_init_failed = False

        # --- Failed-grasp check (src/common/grasp_watch.py) ---
        fails = int(self.get_parameter("grasp_fail_reset").value or 0)
        self.grasp_watch = None
        self.grasp_return_deadline = None   # set while the arm is on its way back to the start pose
        self.grasp_return_started = None
        self.grasp_returns = []             # log step numbers at which a return began (kept in the run's log)
        self.thumb_current = None           # (mA, arrival time)
        if fails > 0:
            why = ("preview" if self.preview else "allow_arm_init is off or arm_init_pose is missing" if self.arm_init_target is None
                   else "no actions_arm / actions_hand output" if not {"actions_arm", "actions_hand"} <= set(self.control_pubs) else "")
            if why:
                self.get_logger().warn(f"Grasp check: off ({why}).")
            else:
                self.grasp_watch = GraspWatch(fails)
                topic = inference_config.get("hand_current_topic", "/right/hand/motor_current")
                self.current_sub = self.create_subscription(
                    Float32MultiArray, topic, self.hand_current_callback, 10, callback_group=self.observation_callbacks,
                )
                self.get_logger().info(
                    f"Grasp check: on. After {fails} failed grasps in a row the arm goes back to the start pose "
                    f"(thumb current from {topic})."
                )

        # --- Command Subscriber ---
        self.command_sub = self.create_subscription(
            ROSString, "/model_inference_command", self.command_callback, 10
        )

        # --- Timer for policy execution ---
        self.policy_timer = self.create_timer(1 / self.control_freq_hz, self.run_policy_cb)
        # Maintain a step counter to name groups incrementally

    def command_callback(self, msg: ROSString):
        """Handle commands received via /model_inference_command."""
        words = msg.data.strip().lower().split()
        command, which = (words[0] if words else ""), " ".join(words[1:])
        if which and command != "start":
            self.get_logger().warn(f"Unknown command: {msg.data.strip()}")
            return
        if command == "start":
            if which not in self.policies:
                self.get_logger().warn(f"Not started: no {which!r} policy is loaded (launch with red_policy_ckpt_path).")
                return
            if self.arm_init_deadline is not None or self.arm_init_failed:
                self.get_logger().warn("Arm initialization is pending or failed. Finish it, retry init_arm, or reset.")
                return
            if self.task_enabled and self.task_command_problem():
                self.get_logger().warn(f"Not started: {self.task_command_problem()}. Set the target in APE first.")
                return
            if not self.running_policy:
                self.active = which
                self.active_ckpt_path, self.policy = self.policies[which]
                self.start_logging()
                self.policy.reset_policy()
                self.policy_stamp = None
                self.task_running_colour = None
                self.grasp_return_deadline = None
                self.grasp_returns = []
                if self.grasp_watch is not None:
                    self.grasp_watch.reset()
                self.running_policy = True
                if len(self.policies) > 1:   # APE reads which one runs from this line
                    self.get_logger().info(f"Policy started. Running the {which or 'main'} policy: {self.active_ckpt_path}")
                else:
                    self.get_logger().info("Policy started.")
        elif command == "stop":
            if self.arm_init_deadline is not None:
                self.abort_arm_init("stopped by operator")
            if self.running_policy:
                self.running_policy = False
                self.grasp_return_deadline = None   # a move back to the start pose ends here too
                self.stop_logging()
                self.get_logger().info("Policy stopped.")
        elif command == "reset":
            if self.running_policy or self.arm_init_deadline is not None:
                self.get_logger().warn("Stop policy execution or arm initialization before resetting.")
                return
            for _, policy in self.policies.values():
                policy.reset_policy()
            self.policy_stamp = None
            self.arm_init_failed = False
            self.get_logger().info("Policy state reset.")
        elif command == "init_arm":
            self.start_arm_init()
        elif command == "quit":
            self.get_logger().info("Exiting.")
            rclpy.try_shutdown()
        else:
            self.get_logger().warn(f"Unknown command: {command}")

    def start_logging(self):
        """Start a new log file for the policy."""
        if self.log_file is not None:
            self.log_file.close()
            self.get_logger().info(f"Closed previous log file: {self.log_filename}")

        parent_dir = os.path.dirname(self.active_ckpt_path)         # -> /.../20250117-231131_egocentric/checkpoints
        parent_parent_dir = os.path.dirname(parent_dir)             # -> /.../20250117-231131_egocentric
        experiment_name = os.path.basename(parent_parent_dir)       # -> 20250117-231131_egocentric

        ckpt_filename = os.path.basename(self.active_ckpt_path)     # -> checkpoint_2150.pth
        ckpt_name_no_ext = os.path.splitext(ckpt_filename)[0]       # -> checkpoint_2150

        # 2) Use current time as the experiment timestamp
        current_time = time.strftime("%Y%m%d-%H%M%S")

        # 3) Construct the log filename
        self.logfile_folder = f"{experiment_name}-{ckpt_name_no_ext}"
        self.logfile_name = f"{current_time}.hdf5"
        os.makedirs(os.path.join(self.logfile_root, self.logfile_folder), exist_ok=True)
        # 4) Now open your HDF5 log file
        self.log_filename = os.path.join(self.logfile_root, self.logfile_folder, self.logfile_name)
        self.log_file = h5py.File(self.log_filename, "w")
        self.log_file.attrs["images_logged"] = self.log_images
        self.get_logger().info(f"Started new log file: {self.log_filename}")   # APE reads the path from this line: keep it alone
        if not self.log_images:
            self.get_logger().info("Camera images are not logged (log_images is false).")
        self.step_idx = 0  # Reset step index for the new log file

    def stop_logging(self):
        """Stop logging and close the log file."""
        if self.log_file is not None:
            self.log_file.close()
            self.get_logger().info(f"Closed log file: {self.log_filename}")
            self.log_file = None
            self.log_filename = None

    def rosimg_to_numpy_resized(self, img, crop,  K=None, D=None, rot90_k=0):
        """
        crop: top, bottom, left, right
        rot90_k, calles np.rot90, counterclockwise
        """
        img = self.bridge.imgmsg_to_cv2(img, "rgb8")
        h, w = img.shape[:2]
        DIM = (w, h)

        if K is not None and D is not None:
            K = np.array(K).reshape(3, 3)
            D = np.array(D).reshape(4, 1)

            new_K = cv2.fisheye.estimateNewCameraMatrixForUndistortRectify(
            K, D, DIM, np.eye(3), balance=0.1
            )
            map1, map2 = cv2.fisheye.initUndistortRectifyMap(
                K, D, np.eye(3), new_K, DIM, cv2.CV_16SC2
            )
            undistorted_img = cv2.remap(img, map1, map2, interpolation=cv2.INTER_LINEAR)
            img = undistorted_img

        img = img[crop[0]:crop[1], crop[2]:crop[3]]

        resized = cv2.resize(img, self.resize_image_size).transpose(2, 0, 1) / 255.0
        if rot90_k != 0:
            resized = np.ascontiguousarray(np.rot90(resized, k=rot90_k, axes=(1, 2)))
        return resized

    def __del__(self):
        """Close the log file in destructor to handle Ctrl+C shutdown."""
        if hasattr(self, 'log_file') and self.log_file is not None:
            self.log_file.close()
            print(f"HDF5 file {self.log_filename} closed.")

    def start_arm_init(self):
        if not self.allow_arm_init or self.running_policy or self.arm_init_deadline is not None:
            self.get_logger().warn("init_arm requires live mode, allow_arm_init, and an idle policy.")
            return
        output = self.control_pubs.get("actions_arm")
        if (
            self.arm_init_target is None
            or not self.arm_command_frame
            or self.actions_cfg.get("actions_arm", {}).get("topic") != "/right/arm/end_effector_pose_cmd"
            or self.observations_cfg.get("qpos_arm") != "/right/arm/end_effector_pose"
            or output is None
            or output.get_subscription_count() == 0
        ):
            self.abort_arm_init("set a verified arm_init_pose and frame and check the right-arm controller connection")
            return
        self.arm_init_failed = False
        self.arm_init_settled_at = None
        self.arm_init_deadline = time.monotonic() + 90.0
        self.get_logger().info("Arm initialization started.")

    def abort_arm_init(self, reason):
        self.arm_init_deadline = None
        self.arm_init_failed = True
        self.get_logger().error(f"Arm initialization stopped: {reason}.")

    def run_arm_init(self):
        now = time.monotonic()
        if now >= self.arm_init_deadline:
            self.abort_arm_init("target not reached within 90 s")
            return
        with self.lock:
            current = self.obs_values["qpos_arm"]
            stamp = self.obs_stamps["qpos_arm"]
            frame = self.arm_observation_frames.get("qpos_arm")
        if (
            current is None or not np.isfinite(current).all()
            or not np.isclose(np.linalg.norm(current[3:]), 1.0, atol=0.001)
            or self.observation_problems({"qpos_arm": stamp})
            or frame != self.arm_command_frame
        ):
            self.abort_arm_init("right-arm feedback is missing, stale, or in a different frame")
            return

        target = self.arm_init_target
        offset = target[:3] - current[:3]
        distance = np.linalg.norm(offset)
        rotation = Rotation.from_quat(current[3:])
        correction = (Rotation.from_quat(target[3:]) * rotation.inv()).as_rotvec()
        angle = np.linalg.norm(correction)
        if distance <= 0.005 and angle <= np.deg2rad(3.0):
            if self.arm_init_settled_at is None:
                self.arm_init_settled_at = now
            elif now - self.arm_init_settled_at >= 0.3:
                self.arm_init_deadline = None
                self.get_logger().info("Arm reached init pose. Ready for start.")
            return

        self.arm_init_settled_at = None
        # Limit each requested displacement relative to the measured pose.
        # A stalled arm cannot accumulate commands further along the path.
        if distance > 0.002:
            offset *= 0.002 / distance
        if angle > 0.015:
            correction *= 0.015 / angle
        quaternion = (Rotation.from_rotvec(correction) * rotation).as_quat()
        next_pose = np.concatenate([current[:3] + offset, quaternion])
        self.control_pubs["actions_arm"].publish(
            self.pose_message(next_pose, self.get_clock().now().to_msg())
        )

    def hand_current_callback(self, msg: Float32MultiArray):
        values = float32_multiarray_to_numpy(msg)
        if len(values) > THUMB_JOINT:
            self.thumb_current = (float(values[THUMB_JOINT]), time.monotonic())

    def grasp_check(self, action_dict):
        """After a published policy step: judge a hand opening, and start the move back when enough grasps failed."""
        hand = action_dict.get("actions_hand")
        if hand is None:
            return
        current = self.thumb_current
        fresh = current is not None and time.monotonic() - current[1] <= self.grasp_return_cfg["current_max_age_s"]
        outcome = self.grasp_watch.step(float(np.mean(hand)), current[0] if fresh else None)
        if outcome:
            self.get_logger().info(f"Grasp check: grasp {outcome} ({self.grasp_watch.streak} failed in a row).")
        if self.grasp_watch.due:
            self.grasp_watch.clear_streak()
            self.grasp_return_started = time.monotonic()
            self.grasp_return_deadline = self.grasp_return_started + self.grasp_return_cfg["timeout_s"]
            self.grasp_returns.append(self.step_idx)
            if self.log_file is not None:
                self.log_file.attrs["grasp_return_steps"] = np.asarray(self.grasp_returns, dtype=np.int64)
            self.get_logger().info(
                f"Grasp check: {self.grasp_watch.limit} failed grasps in a row. Moving back to the start pose."   # APE counts this line
            )

    def end_grasp_return(self, how):
        """The policy takes over again, with no plan left from before the move."""
        took = time.monotonic() - self.grasp_return_started
        self.grasp_return_deadline = None
        self.policy.reset_policy()
        self.policy_stamp = None
        self.task_running_colour = None
        self.get_logger().info(f"Grasp check: {how} after {took:.1f} s. The policy continues.")

    def run_grasp_return(self):
        """One step of the move back to the start pose (arm_init_pose) with the hand open."""
        cfg = self.grasp_return_cfg
        deadline = self.grasp_return_deadline
        if deadline is None:   # a Stop command arrived in between
            return
        if time.monotonic() >= deadline:
            self.end_grasp_return(f"start pose not reached within {cfg['timeout_s']:g} s, move ended")
            return
        with self.lock:
            current = self.obs_values["qpos_arm"]
            stamp = self.obs_stamps["qpos_arm"]
            frame = self.arm_observation_frames.get("qpos_arm")
        if (
            current is None or not np.isfinite(current).all()
            or not np.isclose(np.linalg.norm(current[3:]), 1.0, atol=0.001)
            or self.observation_problems({"qpos_arm": stamp})
            or frame != self.arm_command_frame
        ):
            # No command without a fresh measured pose. The policy pauses on the same condition, so it is safe to hand back.
            self.end_grasp_return("arm feedback missing or stale, move ended")
            return
        next_pose, distance, angle = step_toward(current, self.arm_init_target, cfg["lead_m"], cfg["lead_rad"])
        if distance <= cfg["reach_m"] and angle <= cfg["reach_rad"]:
            self.end_grasp_return("back at the start pose")
            return
        stamp = self.get_clock().now().to_msg()
        messages = {"actions_arm": self.pose_message(next_pose, stamp)}
        if self.hand_open_pose is not None:
            messages["actions_hand"] = numpy_to_float32_multiarray(self.hand_open_pose)
        for key, msg in messages.items():
            self.action_pubs[key].publish(msg)
            self.control_pubs[key].publish(msg)

    def pose_message(self, action, stamp):
        msg = PoseStamped()
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = action[:3].astype(np.float64)
        (
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        ) = action[3:7].astype(np.float64)
        msg.header.stamp = stamp
        msg.header.frame_id = self.arm_command_frame or "panda_link0"
        return msg

    def publish(self, action_dict: dict):
        """Publish each generated action and, in live mode, relay it to the controller."""
        stamp = self.get_clock().now().to_msg()
        messages = {}
        for key, action in action_dict.items():
            if not np.isfinite(action).all():
                self.discard_actions(f"invalid {key} action")
                return False
            if self._is_arm_key(key):
                pose = unit_pose(action)
                if pose is None:
                    length = np.linalg.norm(action[3:]) if action.shape == (7,) else float("nan")
                    self.discard_actions(f"invalid {key} pose (quaternion length {length:.3f})")
                    return False
                messages[key] = self.pose_message(pose, stamp)
            else:
                messages[key] = numpy_to_float32_multiarray(action)

        self.policy_stamp = stamp
        for key, msg in messages.items():
            self.action_pubs[key].publish(msg)
            if key in self.control_pubs:
                self.control_pubs[key].publish(msg)
        return True

    def arm_obs_callback(self, msg: PoseStamped, key: str):
        """Callback to record the current pose for an arm observation key."""
        pose = msg.pose
        position = [pose.position.x, pose.position.y, pose.position.z]
        quaternion = [
            pose.orientation.x,
            pose.orientation.y,
            pose.orientation.z,
            pose.orientation.w,
        ]
        frame = msg.header.frame_id
        if self.arm_command_frame and frame != self.arm_command_frame:
            with self.lock:
                self.obs_values[key] = None
                self.obs_stamps[key] = None
            self.get_logger().warn(
                f"{key} frame {frame!r} differs from {self.arm_command_frame!r}",
                throttle_duration_sec=2.0,
            )
            return
        arrival = self.get_clock().now().nanoseconds / 1e9
        offset = self.clock_offsets[key]
        with self.lock:
            offset.add(rclpy.time.Time.from_msg(msg.header.stamp).nanoseconds / 1e9, arrival)
            self.obs_values[key] = np.concatenate([position, quaternion])
            self.obs_stamps[key] = msg.header.stamp
            self.arm_observation_frames[key] = frame
        self.log_clock_offset(key, offset)

    def log_clock_offset(self, key, offset):
        """Say once, and again when it changes by 10 ms or more, how far the stamping clock is off."""
        m = offset.measured
        if m is None or abs(m - self.clock_offset_logged.get(key, 0.0)) < 0.010:
            return
        self.clock_offset_logged[key] = m
        if offset.value != m:
            self.get_logger().error(f"{key}: its stamps are {m * 1e3:+.0f} ms off this PC's clock; not corrected (more than "
                                    f"{ClockOffset.MAX_S:.0f} s). Sync the NUC's clock.")
        else:
            self.get_logger().info(f"{key}: the stamping clock (NUC) runs {m * 1e3:+.0f} ms against this PC's; ages are corrected for it.")

    def observation_age(self, key, stamp, now):
        """Age of an observation by this PC's clock, corrected for the stamping clock's offset (arm states)."""
        age = (now - rclpy.time.Time.from_msg(stamp)).nanoseconds / 1e9
        offset = self.clock_offsets.get(key)
        return age + offset.value if offset is not None else age

    def hand_obs_callback(self, msg: Float32MultiArray, key: str):
        """Callback to record the current joint state for a hand observation key."""
        state = float32_multiarray_to_numpy(msg)
        value = np.zeros(self.hand_qpos_dim)
        value[:len(state)] = state
        with self.lock:
            self.obs_values[key] = value
            self.obs_stamps[key] = self.get_clock().now().to_msg()

    def task_command_callback(self, msg: ROSString):
        colour = task_command.parse_colour(msg.data, self.task_classes)
        with self.lock:
            changed = colour != self.task_colour
            self.task_text, self.task_colour, self.task_time = msg.data, colour, time.monotonic()
        if changed:
            self.get_logger().info(f"Target command: {msg.data!r} -> {colour or 'no single colour'}")

    def task_command_problem(self):
        """Why the command cannot be used now ("" when it can)."""
        with self.lock:
            text, colour, at = self.task_text, self.task_colour, self.task_time
        if at is None:
            return "no target command received"
        if time.monotonic() - at > TASK_COMMAND_MAX_AGE_S:
            return f"target command is {time.monotonic() - at:.1f} s old"
        if colour is None:
            return f"target command {text!r} names no single colour of {list(self.task_classes)}"
        return ""

    def get_current_observations(self):
        """Gather current observations from cameras, arm(s), and hand(s)."""
        images_and_stamps = {cam.name: cam.get_im() for cam in self.camera_listeners}
        with self.lock:
            state_obs = dict(self.obs_values)
            stamp_dict = dict(self.obs_stamps)
        images = {key: value[0] for key, value in images_and_stamps.items()}
        stamp_dict.update({key: value[1] for key, value in images_and_stamps.items()})
        observations = {**images, **state_obs}
        missing = [key for key, value in observations.items() if value is None]
        if missing or self.observation_problems(stamp_dict):
            return None, stamp_dict

        # Convert ROS images to numpy arrays only after all inputs are available.
        if missing_keys:=(set(self.rgb_process_dict.keys()) - set(images.keys())):
            self.get_logger().warning(f"image keys {missing_keys} are defined in rgb_process_dict but not used. \nCheck if the match {images.keys()}" )
        for k,v in images.items():
            crop = (None,None,None,None)
            rot90_k = 0
            K, D = None, None
            if k in self.rgb_process_dict:
                for operations in self.rgb_process_dict[k]:
                    if operations["type"] == "crop":
                        # Crop the image
                        crop = (operations["top"], operations["bottom"],
                                operations["left"], operations["right"])
                    if operations["type"] == "rotate90":
                        # Rotate the image
                        rot90_k = operations["k"]
                    if operations["type"] == "undistort":
                        # Resize the image
                        K, D = operations["K"], operations["D"]
            images[k] = self.rosimg_to_numpy_resized(v, crop, K, D, rot90_k)

        return {**images, **state_obs}, stamp_dict

    def observation_problems(self, stamp_dict):
        now = self.get_clock().now()
        problems = []
        for key, stamp in stamp_dict.items():
            if stamp is None:
                problems.append(f"{key} missing")
                continue
            age = self.observation_age(key, stamp, now)
            # -0.05 s, not 0: arm-state ages are corrected for the NUC's clock (ClockOffset) and are then the time since
            # arrival, but a sudden clock step needs a few messages to be measured. Without any allowance a NUC clock
            # 1 ms ahead caused most "Policy output paused" steps (2026-11-25).
            if not -0.05 <= age <= self.max_observation_age:
                problems.append(f"{key} age {age:.3f} s")
        return problems

    def oldest_observation_age(self, stamp_dict):
        now = self.get_clock().now()
        ages = [self.observation_age(key, stamp, now) for key, stamp in stamp_dict.items() if stamp is not None]
        return max(ages, default=0.0)

    def publish_timing(self, step_s, stamp_dict, model_ran, published):
        self.timing_pub.publish(Float32MultiArray(data=[
            step_s * 1e3, self.oldest_observation_age(stamp_dict) * 1e3, self.max_observation_age * 1e3,
            float(model_ran), float(published),
        ]))

    def discard_actions(self, reason):
        self.policy.reset_policy()
        self.policy_stamp = None
        self.get_logger().warn(f"Policy output paused: {reason}", throttle_duration_sec=2.0)

    def run_policy_cb(self):
        """Compute an action only when every observation is fresh."""
        if self.arm_init_deadline is not None:
            self.run_arm_init()
            return
        if not self.running_policy:
            return
        if self.grasp_return_deadline is not None:
            self.run_grasp_return()
            return

        obs_dict, stamp_dict = self.get_current_observations()
        problems = self.observation_problems(stamp_dict)
        if obs_dict is None or problems:
            self.discard_actions(", ".join(problems) or "missing observation")
            return
        if self.task_enabled:
            problem = self.task_command_problem()
            if problem:
                self.task_running_colour = None
                self.discard_actions(problem)
                return
            colour = self.task_colour
            if colour != self.task_running_colour:
                # a new target: drop the plans made for the previous one, so the next step plans afresh
                if self.task_running_colour is not None:
                    self.get_logger().info(f"Target changed to {colour}: starting a new plan.")
                self.policy.reset_policy()
                self.task_running_colour = colour
            obs_dict[self.task_key] = np.asarray(task_command.one_hot(colour, self.task_classes), dtype=np.float32)

        dbg_info = {} if self.logfile_root != "" else None
        # The model only runs when the policy starts a new plan (every `update_every` steps).
        model_ran = getattr(self.policy, "_policy_step_cnt", 0) == 0
        step_started = time.perf_counter()
        # Convert to torch tensors, run policy
        with torch.inference_mode():
            obs_torch = {k: torch.tensor(v).float().unsqueeze(0) for k, v in obs_dict.items()} # add batch dimension
            actions = self.policy.predict_action(obs_torch, dbg_info)
            action_dict = {key: actions[key][0].cpu().numpy() for key in self.actions_cfg}
        step_s = time.perf_counter() - step_started   # .cpu() above waits for the GPU, so this is the full time

        problems = self.observation_problems(stamp_dict)
        self.publish_timing(step_s, stamp_dict, model_ran, published=not problems)
        if problems:
            self.discard_actions(", ".join(problems))
            return

        # Warn about the gap between action publications.
        if self.policy_stamp is not None:
            time_diff = rclpy.time.Time.from_msg(self.get_clock().now().to_msg()) - rclpy.time.Time.from_msg(self.policy_stamp)
            if time_diff.nanoseconds / 1e9 > self.max_observation_age:
                self.get_logger().warn(f"Policy execution is too slow ({time_diff.nanoseconds / 1e9:.3f} s).")
        if not self.publish(action_dict):
            return

        # Log the actions if logging is enabled
        if self.log_file is not None:
            # Log actions in actions/{key} format
            action_group = self.log_file.create_group(f"step_{self.step_idx}/actions")
            for k, v in action_dict.items():
                action_group.create_dataset(f"{k}", data=v)

            # Log observations in obs_{k} format
            obs_group = self.log_file.create_group(f"step_{self.step_idx}/observations")
            for k, v in obs_dict.items():
                if not self.log_images and k in self.image_keys:
                    continue
                obs_group.create_dataset(f"{k}", data=v)

            # Log debug information in dbg/{k} format (if available)
            if dbg_info is not None:
                dbg_group = self.log_file.create_group(f"step_{self.step_idx}/dbg")
                for k, v in dbg_info.items():
                    if isinstance(v, torch.Tensor) or isinstance(v, np.ndarray):
                        if isinstance(v, torch.Tensor):
                            v = v.detach().cpu()
                        dbg_group.create_dataset(f"{k}", data=v)
            self.log_file.flush()
            self.step_idx += 1
        if self.grasp_watch is not None:
            self.grasp_check(action_dict)

def main(args=None):
    rclpy.init(args=args)
    node = PolicyPlayerAgent()
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        executor.shutdown()
        node.stop_logging()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
