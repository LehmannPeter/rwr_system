"""experiments/ros1_impedance_relay.py: command checks, frame transforms, and the node itself in a loopback.

Needs no robot and no NUC. From the workspace root:
ROS_DOMAIN_ID=181 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST python -m pytest -q src/rwr_system/tests/offline/test_ros1_impedance_relay.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "experiments"))
import ros1_impedance_relay as relay  # noqa: E402

WS_MIN, WS_MAX = np.array(relay.WORKSPACE_MIN), np.array(relay.WORKSPACE_MAX)
DOWN = [1.0, 0.0, 0.0, 0.0]   # gripper pointing down


def test_check_command_passes_and_normalises():
    pos, q, clamped, reason = relay.check_command([0.45, 0.0, 0.40], DOWN, WS_MIN, WS_MAX)
    assert reason == "" and not clamped
    assert np.allclose(pos, [0.45, 0.0, 0.40]) and np.allclose(q, DOWN)


def test_check_command_rescales_quaternion():
    pos, q, clamped, reason = relay.check_command([0.45, 0.0, 0.40], [1.1, 0.0, 0.0, 0.0], WS_MIN, WS_MAX)
    assert pos is not None and np.allclose(q, DOWN)


@pytest.mark.parametrize("position, quat, why", [
    ([np.nan, 0.0, 0.4], DOWN, "non-finite"),
    ([0.0, 0.0, 0.0], DOWN, "origin"),
    ([0.45, 0.0, 0.4], [0.0, 0.0, 0.0, 0.0], "quaternion"),
    ([0.45, 0.0, 0.4], [0.3, 0.0, 0.0, 0.0], "quaternion"),
    ([0.45, 0.0, 0.4], [np.inf, 0.0, 0.0, 0.0], "quaternion"),
])
def test_check_command_drops(position, quat, why):
    pos, q, clamped, reason = relay.check_command(position, quat, WS_MIN, WS_MAX)
    assert pos is None and why in reason


def test_check_command_clamps_to_box():
    # Recorded teleop commands went down to x -0.40 and z -0.02 (s01-s30).
    pos, q, clamped, reason = relay.check_command([-0.40, 0.0, -0.02], DOWN, WS_MIN, WS_MAX)
    assert clamped and np.allclose(pos, [WS_MIN[0], 0.0, WS_MIN[2]])


def test_compose_inverse_roundtrip():
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(size=4)
        a = (rng.normal(size=3), q / np.linalg.norm(q))
        q = rng.normal(size=4)
        b = (rng.normal(size=3), q / np.linalg.norm(q))
        p, r = relay.compose(relay.inverse(a), relay.compose(a, b))
        assert np.allclose(p, b[0]) and abs(abs(np.dot(r, b[1])) - 1.0) < 1e-9


def test_rotation_matches_matrix():
    # 90 deg about z: x axis -> y axis
    q = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    assert np.allclose(relay.quat_rotate(q, [1.0, 0.0, 0.0]), [0.0, 1.0, 0.0])


def test_node_loopback():
    """The node between a fake bridge and a fake teleop, in the test domain: transforms, freshness gate, drops."""
    import rclpy
    from geometry_msgs.msg import PoseStamped
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.parameter import Parameter

    rclpy.init()
    try:
        # A non-identity world -> base transform: base 0.1 m along world x, turned 90 deg about z.
        rot = [0.0, 0.0, float(np.sin(np.pi / 4)), float(np.cos(np.pi / 4))]
        rel = relay.Ros1ImpedanceRelay(parameter_overrides=[
            Parameter("world_to_base_translation", value=[0.1, 0.0, 0.0]),
            Parameter("world_to_base_rotation_xyzw", value=rot)])
        io = rclpy.create_node("relay_test_io")
        got_cmd, got_pose = [], []
        io.create_subscription(PoseStamped, "/equilibrium_pose", got_cmd.append, 10)
        io.create_subscription(PoseStamped, "/right/arm/end_effector_pose", got_pose.append, 10)
        state_pub = io.create_publisher(PoseStamped, "/franka/ee_pose", 10)
        cmd_pub = io.create_publisher(PoseStamped, "/right/arm/end_effector_pose_cmd", 10)
        ex = SingleThreadedExecutor()
        ex.add_node(rel), ex.add_node(io)

        def spin(cond, timeout=3.0):
            end = time.time() + timeout
            while time.time() < end and not cond():
                ex.spin_once(timeout_sec=0.02)

        def pose(xyz, q, frame):
            m = PoseStamped()
            m.header.frame_id = frame
            m.header.stamp = io.get_clock().now().to_msg()
            m.pose.position.x, m.pose.position.y, m.pose.position.z = xyz
            m.pose.orientation.x, m.pose.orientation.y, m.pose.orientation.z, m.pose.orientation.w = q
            return m

        spin(lambda: cmd_pub.get_subscription_count() and state_pub.get_subscription_count()
             and io.count_publishers("/equilibrium_pose"), 5.0)

        # No arm pose yet: the command is dropped.
        cmd_pub.publish(pose((0.45, 0.0, 0.40), DOWN, "world"))
        spin(lambda: False, 0.3)
        assert got_cmd == [] and rel.counts["dropped"] == 1

        # Arm pose in the base frame -> world: base (0.2, 0, 0.3) is world (0.1, 0.2, 0.3).
        state_pub.publish(pose((0.2, 0.0, 0.3), DOWN, "panda_link0"))
        spin(lambda: got_pose)
        p = got_pose[-1].pose.position
        assert got_pose[-1].header.frame_id == "world"
        assert np.allclose([p.x, p.y, p.z], [0.1, 0.2, 0.3], atol=1e-9)

        # Command in world -> base: world (0.45, 0, 0.4) is base (0, -0.35, 0.4).
        cmd_pub.publish(pose((0.45, 0.0, 0.40), DOWN, "world"))
        spin(lambda: got_cmd)
        c = got_cmd[-1]
        assert c.header.frame_id == "panda_link0"
        assert np.allclose([c.pose.position.x, c.pose.position.y, c.pose.position.z], [0.0, -0.35, 0.40], atol=1e-9)
        q = [c.pose.orientation.x, c.pose.orientation.y, c.pose.orientation.z, c.pose.orientation.w]
        assert np.isclose(np.linalg.norm(q), 1.0)

        # Wrong frame and the origin are dropped; nothing more reaches the controller.
        n = len(got_cmd)
        cmd_pub.publish(pose((0.45, 0.0, 0.40), DOWN, "panda_link0"))
        cmd_pub.publish(pose((0.0, 0.0, 0.0), DOWN, "world"))
        spin(lambda: False, 0.3)
        assert len(got_cmd) == n

        # Stale arm pose: dropped again.
        rel.last_state -= 1.0
        cmd_pub.publish(pose((0.45, 0.0, 0.40), DOWN, "world"))
        spin(lambda: False, 0.3)
        assert len(got_cmd) == n
        rel.destroy_node(), io.destroy_node()
    finally:
        rclpy.shutdown()
