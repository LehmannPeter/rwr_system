# Driving the arm with the NUC's ROS 1 impedance controller

The NUC has a second Franka controller next to multipanda_ros2: `franka_human_friendly_controllers/cartesian_variable_impedance_controller` (ROS 1 Noetic, `~/ros1_ws`). On long moves it should be about twice as fast as multipanda's MPC. `experiments/ros1_impedance_relay.py` connects it to our topics, so the teleop, APE's moves and the inference node drive it unchanged.

Status (2026-12-03): written and tested offline only (`tests/offline/test_ros1_impedance_relay.py`). It has not driven the arm yet. Nothing on the NUC was changed for it: the controller, its settings, the ROS 1 → ROS 2 bridge and `~/franka_relay_fast.py` were already there.

## How it compares with multipanda

| | multipanda MPC (default) | ROS 1 impedance controller |
|---|---|---|
| Top speed, long move along one axis | 0.15 m/s | about 0.32 m/s (estimate) |
| Top speed, diagonal move | 0.15 m/s | up to about 0.45–0.55 m/s (the clip is per axis) |
| Rotation | about 0.84 rad/s | about 0.47 rad/s per axis |
| What sets the speed | reference model, `max_accel` 3.5 | error clip `max_delta_lin` 0.02 m and `max_delta_ori` 0.15 rad, against damping 2·√K |
| Stiffness | | 1000 N/m, 40 Nm/rad (`config/hf_compliance_defaults.yaml`) |
| Largest pull | | 20 N per axis |
| Joint-limit and workspace protection | yes | none in the controller; the relay clamps to a workspace box |
| Collision thresholds | multipanda's | 100 N / 100 Nm on every axis (very permissive) |
| End-effector frame | Franka Desk's | the same (both use `O_T_EE`) |

The speeds are estimates from the settings (clipped spring force against damping, arm inertia ignored), not measurements. The error clip can be changed while it runs, without editing files:

```bash
rosrun dynamic_reconfigure dynparam set /dynamic_reconfigure_compliance_param_node max_delta_lin 0.03
```

## Data flow

```
Robot PC (ROS 2 Humble, domain 7)                 NUC
teleop / APE / inference
  /right/arm/end_effector_pose_cmd (world)
        -> ros1_impedance_relay.py -> /equilibrium_pose (base) -> ros1_bridge (Foxy) -> controller (ROS 1)
  /right/arm/end_effector_pose (world)
        <- ros1_impedance_relay.py <- /franka/ee_pose (base) <- ros1_bridge <- franka_relay_fast.py <- franka_state_controller
```

`world` is the robot base on this station (identity in multipanda's `hardware_layout.yaml`, arm `right`). If that changes, set the relay's `world_to_base_translation` and `world_to_base_rotation_xyzw` to the same values.

## Starting it

Two people at the robot, one at the stop button. Only one controller can drive the arm. Stop multipanda first: press Ctrl+C in its launch on the NUC.

On the NUC, in three terminals. Use the robot's address from the course wiki; it is not written in this repo.

1. Controller (it holds the arm where it is when it starts):
   ```bash
   source /opt/ros/noetic/setup.bash && source ~/ros1_ws/devel/setup.bash
   roslaunch franka_human_friendly_controllers cartesian_variable_impedance_controller.launch \
     robot_ip:=<FRANKA_IP> load_gripper:=False arm_id:=panda gui:=false
   ```
2. State relay, which publishes `/franka/ee_pose`, `/franka/joint_states`, `/franka/robot_mode` and more at 30 Hz:
   ```bash
   source /opt/ros/noetic/setup.bash && source ~/ros1_ws/devel/setup.bash
   python3 ~/franka_relay_fast.py
   ```
3. Bridge, in our ROS 2 domain:
   ```bash
   source /opt/ros/noetic/setup.bash && source /opt/ros/foxy/setup.bash
   export ROS_MASTER_URI=http://localhost:11311 ROS_DOMAIN_ID=7 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
   ros2 run ros1_bridge dynamic_bridge
   ```
   `dynamic_bridge` bridges a topic once both sides have a matching publisher and subscriber. The relay creates them for the two pose topics.

On the Robot PC, with the session environment (`ROS_DOMAIN_ID=7`, CycloneDDS, `CYCLONEDDS_URI`; see `CLAUDE.md`, Session workflow):

```bash
ros2 run experiments ros1_impedance_relay.py
```

Every 5 s it logs the arm pose rate (about 30 Hz) and how many commands it forwarded, clamped and dropped.

Check before moving: `ros2 topic hz /right/arm/end_effector_pose` shows about 30 Hz, and the pose matches the arm. Then start the teleop or APE's moves as usual. Start with a short move.

To go back to multipanda: stop the ROS 1 controller (Ctrl+C in terminal 1) and the relay, then start multipanda as usual. Terminals 2 and 3 can be stopped as well.

## What the relay checks

The ROS 1 controller takes any target without checks, so the relay checks each command:

- It drops commands with non-finite values, a quaternion of length below 0.5 or above 1.5, the exact origin (an unset pose), or a `frame_id` other than `world` or empty. It rescales other quaternions to length 1.
- It clamps the position to the workspace box, x 0.05–0.80, y −0.45–0.45, z 0.14–0.60 m (world). The 44 archived demos s01–s30 reached x 0.08–0.74, y −0.35–0.34 and z 0.15–0.42 at the flange. Their teleop commands went much further (x down to −0.40, z down to −0.02). multipanda absorbed that; this controller would follow it, and could press the hand into the table with 20 N. Change the box with the `workspace_min` and `workspace_max` parameters.
- It forwards nothing while the arm pose is older than 0.5 s (`state_timeout_s`), for example when the bridge or `franka_relay_fast.py` is not running.

When a command is dropped, the controller stays at its last target.

## What does not work with it

- **APE's robot panel and policy start.** APE reads multipanda's robot state `/paco/franka_robot_state_broadcaster/robot_state` for the robot mode, errors, joints and end-effector settings. It also requires a subscriber in the `/paco` namespace before a live policy start. Neither exists with this controller, so APE refuses live policy starts. Teleop launches started from a terminal are not affected. The bridge does bring `/franka/joint_states` and `/franka/robot_mode` to ROS 2, but APE does not read them yet.
- **Recorded diagnostics.** Recordings do not get `/right/arm/joint_position` or `joint_torque`, and APE's end-effector check cannot run.
- **APE's end-effector settings buttons**, which use multipanda's services.
- Nothing changes in the pose rate: 30 Hz (`franka_state_controller` `publish_rate`), the same as multipanda in the recordings (29.4 Hz in `20261203_192646`).
- **Training data.** Demos recorded with this controller have different dynamics from the multipanda demos. A policy trained on one should be run on the same controller.
