#!/usr/bin/env python3
"""Relay between our arm topics and the NUC's ROS 1 impedance controller (instead of multipanda_ros2).

The NUC also has a ROS 1 (Noetic) controller: franka_human_friendly_controllers/cartesian_variable_impedance_controller
in ~/ros1_ws, with a ros1_bridge (Foxy) configuration (~/bridge_panda.yaml) and a state relay (~/franka_relay_fast.py).
It drives the arm faster on long moves than multipanda's MPC (about 0.3 m/s per axis instead of 0.15 m/s), because
its only speed limit is the clipped spring error (2 cm, 0.15 rad) against the damping. This node lets the teleop,
APE's moves and the inference node drive it unchanged:

    /right/arm/end_effector_pose_cmd  (world)  ->  /equilibrium_pose  (robot base, ROS 1 via the bridge)
    /franka/ee_pose  (robot base, ROS 1 via the bridge)  ->  /right/arm/end_effector_pose  (world)

Both controllers use the same end-effector frame: the one set in Franka Desk (identity = flange, checked 2026-12-03).
world -> robot base is identity on this station (multipanda's hardware_layout.yaml, arm "right"); the parameters
below allow another transform.

Checks on every command, because the ROS 1 controller accepts any target without checks:
  - non-finite values or a quaternion of length < 0.5 or > 1.5 are dropped; others are rescaled to length 1;
  - the exact origin (0, 0, 0) is dropped (an unset pose);
  - the position is clamped to the workspace box (world frame);
  - nothing is forwarded while the measured pose is older than state_timeout_s (bridge or controller not running).
A dropped command leaves the controller at its last target. The controller itself limits the pull to 20 N per axis
(max_delta_lin 0.02 m x 1000 N/m), but has no joint-limit or workspace protection of its own.

Not provided (APE reads them from multipanda's robot state, /paco/franka_robot_state_broadcaster/robot_state):
robot mode, errors, joint states, end-effector parameters; and APE's "controller listening" check looks for a
subscriber in the /paco namespace. The bridge publishes /franka/joint_states and /franka/robot_mode in ROS 2 directly.

Run on the Robot PC (domain 7, CycloneDDS, CYCLONEDDS_URI as in CLAUDE.md "Session workflow"):
    ros2 run experiments ros1_impedance_relay.py
NUC side (only one controller may run: stop multipanda first): see experiments/ROS1_IMPEDANCE.md.
"""
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node

# Workspace box in the world frame (m). The 44 archived demos (s01-s30) reached x 0.08..0.74, y -0.35..0.34,
# z 0.15..0.42 (flange); their commands went far outside that (x down to -0.40, z down to -0.02), which multipanda
# absorbed but this controller would follow, up to pressing into the table with 20 N.
WORKSPACE_MIN = [0.05, -0.45, 0.14]
WORKSPACE_MAX = [0.80, 0.45, 0.60]


def quat_mul(a, b):
    """Hamilton product of quaternions given as (x, y, z, w)."""
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ])


def quat_conj(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def quat_rotate(q, v):
    return quat_mul(quat_mul(q, np.array([v[0], v[1], v[2], 0.0])), quat_conj(q))[:3]


def compose(a, b):
    """a * b for poses (position, quaternion xyzw)."""
    (pa, qa), (pb, qb) = a, b
    return pa + quat_rotate(qa, pb), quat_mul(qa, qb)


def inverse(a):
    p, q = a
    qi = quat_conj(q)
    return -quat_rotate(qi, p), qi


def unit_quat(q, low=0.5, high=1.5):
    """q rescaled to length 1, or None if it is not finite or its length is outside low..high."""
    q = np.asarray(q, dtype=float)
    n = float(np.linalg.norm(q))
    if not np.all(np.isfinite(q)) or not low <= n <= high:
        return None
    return q / n


def check_command(position, quat, ws_min, ws_max):
    """(position, unit quaternion, clamped, reason): the command to forward in the world frame, or None and the reason."""
    p = np.asarray(position, dtype=float)
    if not np.all(np.isfinite(p)):
        return None, None, False, "non-finite position"
    if not np.any(p):
        return None, None, False, "position is the origin (unset pose)"
    q = unit_quat(quat)
    if q is None:
        return None, None, False, f"invalid quaternion (length {float(np.linalg.norm(quat)):.3f})"
    c = np.clip(p, ws_min, ws_max)
    return c, q, bool(np.any(c != p)), ""


class Ros1ImpedanceRelay(Node):
    def __init__(self, **node_kwargs):
        super().__init__("ros1_impedance_relay", **node_kwargs)
        self.declare_parameter("cmd_topic", "/right/arm/end_effector_pose_cmd")
        self.declare_parameter("pose_topic", "/right/arm/end_effector_pose")
        self.declare_parameter("ros1_cmd_topic", "/equilibrium_pose")
        self.declare_parameter("ros1_pose_topic", "/franka/ee_pose")
        self.declare_parameter("world_frame", "world")
        self.declare_parameter("base_frame", "panda_link0")
        self.declare_parameter("world_to_base_translation", [0.0, 0.0, 0.0])
        self.declare_parameter("world_to_base_rotation_xyzw", [0.0, 0.0, 0.0, 1.0])
        self.declare_parameter("workspace_min", WORKSPACE_MIN)
        self.declare_parameter("workspace_max", WORKSPACE_MAX)
        self.declare_parameter("state_timeout_s", 0.5)
        # false: keep the NUC's stamp (as multipanda does; the inference node corrects the NUC clock offset).
        self.declare_parameter("restamp", False)

        g = lambda name: self.get_parameter(name).value  # noqa: E731
        self.world_frame, self.base_frame = g("world_frame"), g("base_frame")
        rot = unit_quat(g("world_to_base_rotation_xyzw"))
        if rot is None:
            raise ValueError("world_to_base_rotation_xyzw is not a valid quaternion")
        self.world_to_base = (np.array(g("world_to_base_translation"), dtype=float), rot)
        self.base_to_world = inverse(self.world_to_base)
        self.ws_min = np.array(g("workspace_min"), dtype=float)
        self.ws_max = np.array(g("workspace_max"), dtype=float)
        if self.ws_min.shape != (3,) or self.ws_max.shape != (3,) or np.any(self.ws_min >= self.ws_max):
            raise ValueError("workspace_min and workspace_max must be 3 values each, min < max")
        self.state_timeout = float(g("state_timeout_s"))
        self.restamp = bool(g("restamp"))

        self.last_state = None   # monotonic time of the last measured pose
        self.counts = {"cmd": 0, "forwarded": 0, "clamped": 0, "dropped": 0, "state": 0}

        self.pub_ros1_cmd = self.create_publisher(PoseStamped, g("ros1_cmd_topic"), 10)
        self.pub_pose = self.create_publisher(PoseStamped, g("pose_topic"), 10)
        self.create_subscription(PoseStamped, g("cmd_topic"), self.on_cmd, 10)
        self.create_subscription(PoseStamped, g("ros1_pose_topic"), self.on_state, 10)
        self.create_timer(5.0, self.report)
        self.get_logger().info(
            f"{g('cmd_topic')} -> {g('ros1_cmd_topic')}, {g('ros1_pose_topic')} -> {g('pose_topic')}; "
            f"workspace {self.ws_min.tolist()} .. {self.ws_max.tolist()} (world)")

    def now_s(self):
        return self.get_clock().now().nanoseconds * 1e-9

    def on_state(self, msg):
        p, o = msg.pose.position, msg.pose.orientation
        q = unit_quat([o.x, o.y, o.z, o.w])
        if q is None:
            return
        pw, qw = compose(self.world_to_base, (np.array([p.x, p.y, p.z]), q))
        out = PoseStamped()
        out.header.stamp = self.get_clock().now().to_msg() if self.restamp else msg.header.stamp
        out.header.frame_id = self.world_frame
        out.pose.position.x, out.pose.position.y, out.pose.position.z = (float(v) for v in pw)
        out.pose.orientation.x, out.pose.orientation.y, out.pose.orientation.z, out.pose.orientation.w = (float(v) for v in qw)
        self.pub_pose.publish(out)
        self.last_state = self.now_s()
        self.counts["state"] += 1

    def on_cmd(self, msg):
        self.counts["cmd"] += 1
        log = self.get_logger()
        if msg.header.frame_id not in ("", self.world_frame):
            self.counts["dropped"] += 1
            log.warn(f"Command dropped: frame '{msg.header.frame_id}', expected '{self.world_frame}'", throttle_duration_sec=2.0)
            return
        if self.last_state is None or self.now_s() - self.last_state > self.state_timeout:
            self.counts["dropped"] += 1
            log.warn("Command dropped: no current arm pose from the NUC (bridge, franka_relay_fast.py or controller not running)",
                     throttle_duration_sec=2.0)
            return
        p, o = msg.pose.position, msg.pose.orientation
        pos, quat, clamped, reason = check_command([p.x, p.y, p.z], [o.x, o.y, o.z, o.w], self.ws_min, self.ws_max)
        if pos is None:
            self.counts["dropped"] += 1
            log.warn(f"Command dropped: {reason}", throttle_duration_sec=2.0)
            return
        if clamped:
            self.counts["clamped"] += 1
            log.warn(f"Command clamped to the workspace box: ({p.x:.3f}, {p.y:.3f}, {p.z:.3f}) -> "
                     f"({pos[0]:.3f}, {pos[1]:.3f}, {pos[2]:.3f})", throttle_duration_sec=2.0)
        pb, qb = compose(self.base_to_world, (pos, quat))
        out = PoseStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = self.base_frame
        out.pose.position.x, out.pose.position.y, out.pose.position.z = (float(v) for v in pb)
        out.pose.orientation.x, out.pose.orientation.y, out.pose.orientation.z, out.pose.orientation.w = (float(v) for v in qb)
        self.pub_ros1_cmd.publish(out)
        self.counts["forwarded"] += 1

    def report(self):
        c = self.counts
        age = "none" if self.last_state is None else f"{self.now_s() - self.last_state:.2f} s"
        self.get_logger().info(
            f"last 5 s: pose {c['state'] / 5:.0f} Hz (last {age} ago), commands {c['cmd']}: "
            f"forwarded {c['forwarded']}, clamped {c['clamped']}, dropped {c['dropped']}")
        for k in c:
            c[k] = 0


def main():
    rclpy.init()
    node = Ros1ImpedanceRelay()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
