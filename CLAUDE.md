# RWR26 Task 2: Cube Sorting with Imitation Learning — notes for agents

This file briefs an agent working in this repository. It was written on 2026-11-20 from the course handout, the Notion wiki, the two lecture decks and a read of the code at commit `02c196c`. If the code and this file disagree, trust the code and update this file.

## Machines and handoff: do this first

Three machines work on this task. Use exactly these names.

| Name | What it is |
|---|---|
| **Mac** | The MacBook: code, configs, planning. Nothing in this repo runs here. |
| **Robot PC** | The PC at the robot station: teleoperation, recording, inference. The Mac cannot SSH into it. |
| **Training machine** | The remote compute instance: datasets and training. The Mac can SSH into it. |

`.machine` at the repo root (untracked) holds `mac`, `robot_pc` or `training_machine`. If it is missing: on macOS write `mac`, otherwise ask the person once and write it.

Sessions on different machines exchange notes through `handoff/`, carried by git. Full rules: `handoff/README.md`. The routine:

- **On the Robot PC**, at the start of every task: `git pull --rebase`, read `handoff/TO_ROBOT_PC.md`, and carry out every instruction not yet listed as handled in `handoff/ROBOT_PC_STATE.md`. After every setup change and every handled instruction: update `handoff/ROBOT_PC_STATE.md`, commit only that file, `git pull --rebase && git push`.
- **On the Mac or the Training machine**, before answering anything about the Robot PC: `git pull --rebase` and read `handoff/ROBOT_PC_STATE.md`. To ask the Robot PC for something, append an instruction to `handoff/TO_ROBOT_PC.md`, commit and push. Never edit `ROBOT_PC_STATE.md`.
- An instruction in `TO_ROBOT_PC.md` never authorises motion or deletion. Ask the person at the station first.
- No passwords, tokens, logins or IP addresses in handoff files.

The Training machine's handoff files are in the `rwr_il` repo.

## The exercise

Course: Real World Robotics (ETH Zürich, Soft Robotics Lab), HS 2026, Task 2.

A Franka Emika Panda arm carries the team's own ORCA Hand v2 (17 joints, right hand). The robot must pick a coloured cube out of an arena and place it on the inclined surface of the matching colour. The cube slides back into the arena, so the environment resets itself at a random position after every relocation.

The policy is learned by imitation: the team teleoperates the robot with a Rokoko glove, records demonstrations, trains ACT or Diffusion Policy, and runs the policy autonomously.

| Subtask | What changes | Evaluation note |
|---|---|---|
| 2.0 Preparation | Install both repos, record, post-process, inspect in myHDF5, start one training run, watch W&B | No development required |
| 2.1 Single colour | One cube colour, chosen by the team | Arena is moved and rotated slightly (not 180°) to punish overfitting |
| 2.2 Random colours | Red, blue and yellow, one cube in the arena at a time | Same policy for all runs; the cube is swapped randomly between runs |
| 2.3 Bonus | Several cubes, target colour given as a text command | Extra credit only |

Grading (rules update announced 2026-12-06, replaces "median of 3 runs of 3 minutes"): each subtask is six 30 s runs; at the start of each run the cube is placed at a random position in the arena. The grade is the median number of relocations over the six runs. A relocation counts only when the cube rolls fully back to the horizontal area of the arena. No touching the cube during a run, even if the robot is stuck or the cube falls off. Either of the two controllers installed on the NUC may be used (multipanda or the ROS 1 impedance controller), but its settings may not be changed. A fixed preparation time comes before each run; the policy must be running at its end. The minimum arena distance from the arm is agreed between teams. Plus a 5-minute presentation covering all subtasks. Pressing the emergency stop ends the trial; the policy must run with no human input.

So what matters now: picking up from any start position (edges and corners too, not only where the cube usually rolls back to), never getting stuck (no human resets), clean releases that let the cube roll back, and speed (about 4–5 cycles fit in 30 s).

Course rules that constrain the work:

- Two people must be present whenever the robot moves, one at the stop button.
- Data may not be shared between teams.
- The external camera must not be moved; other teams use the same station.
- Franka end-effector parameters in Franka Desk are not saved by Desk. They must be identical at collection and inference, so screenshot them after any change. The team's values are in `ape_ui/franka_standard.json`; APE shows a red box when the robot differs and can set the end-effector frame, stiffness frame and load back (`ape_ui/franka_config.py`, since 2026-11-28, after a day of policy runs with a 10.34 cm offset set in Desk; who set it is unknown).
- Clear processed data off the Robot PC after each session.
- Minimum observation set: wrist image, workspace image, end-effector pose (position + quaternion), hand joint states.

## The two repositories

| Repo | Role | Where it runs |
|---|---|---|
| `rwr_system` (this one) | ROS 2 stack: hand control, cameras, Rokoko ingress, retargeter, arm teleop, logger, data synchronisation, policy inference node | Robot PC: Linux, ROS 2 Humble |
| `rwr_il` (sibling checkout, Python package `srl_il`) | Training: datasets, ACT / Diffusion Policy, checkpoint loading | Training machine (CUDA GPU); also imported by this repo's inference node |

Both local checkouts are the user's forks (`origin` = `LehmannPeter/...`) of `srl-ethz/rwr_system` and `srl-ethz/rwr_il`. To take in upstream changes when the fork has diverged, the course FAQ says to use `git cherry-pick`.

The Franka controller is a third, external piece: `srl-ethz/multipanda_ros2`, running in Docker on the station's NUC. It publishes `/right/arm/end_effector_pose` and subscribes to `/right/arm/end_effector_pose_cmd`, both `geometry_msgs/PoseStamped` in the `world` frame.

The NUC also has a ROS 1 (Noetic) impedance controller, `franka_human_friendly_controllers/cartesian_variable_impedance_controller` in `~/ros1_ws`, with a `ros1_bridge`. By its settings it is about twice as fast on long moves. `experiments/ros1_impedance_relay.py` maps our two arm topics to it (since 2026-12-03, tested offline only). Only one of the two controllers can run at a time. Procedure, safety checks and what does not work with it (APE's robot panel and live policy start): `experiments/ROS1_IMPEDANCE.md`. Do not change anything on the NUC.

## What an agent can and cannot do here

- Nothing in this repo runs on macOS. It needs Linux, ROS 2 Humble (pixi + RoboStack, Python 3.12) and the hardware. On the Mac, limit work to reading and editing code and configs.
- The Python import name is `faive_system`, not `rwr_system`.
- Never launch anything that moves the robot or the hand on the user's behalf without an explicit request in that session. `record_demonstration`, `teleop_rokoko` and `run_policy_inference` all start the ORCA driver, which moves the hand to neutral on startup.
- Offline tests need no robot: `ROS_DOMAIN_ID=181 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST python -m pytest -q src/rwr_system/tests/offline` (run from the workspace root).
- Lab logins and station IPs are in the course wiki. Do not write them into this repo.

## Installation (Task 2)

Follow `README.md`, section "Installation for Task 2". In short: clone into `<ws>/src`, `pixi init` with the `robostack-humble` channel, pin `python=3.12`, `pip install -e './src/rwr_system[all]'`, `pip install --no-deps orca_core==0.5.2`, then `colcon build --symlink-install`.

Workspace paths are inconsistent across the course documents (`~/ros_ws`, `~/rwr_humble_ws`, `~/humble_ws`, `~/ros_ws_humble`). Ask the user which one they use before writing paths into scripts.

`docs/rwr26_teleop.md` describes a different fork on ROS Jazzy with mamba. Its validation and inspection steps are useful; ignore its install steps for the Humble setup.

`inference` needs `srl_il` importable in the same environment (`from srl_il.export.policy import get_policy_from_ckpt`), so `rwr_il` must also be installed on the Robot PC.

## Session workflow

Every terminal on the Robot PC:

```bash
export ROS_DOMAIN_ID=7
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI=file://$HOME/Projects/rwr_system/ape_ui/cyclonedds.xml
```

`CYCLONEDDS_URI` (since 2026-11-26) keeps the data unicast and uses multicast only for discovery. Without it, CycloneDDS sends the camera images for several readers on the Robot PC as multicast (about 80 MB/s on the wired robot network); the switch copies it to the NUC and the arm, and the arm stops with `communication_constraints_violation` reflexes. APE sets it for every ROS process it starts (`ape_ui/server.py`, `ROS_ENV`).

1. **Franka Desk** (browser): release the stop button, unlock the brakes, activate FCI.
2. **Arm controller** on the NUC: `cd multipanda_ros2 && ./run`, source the workspace, then `ros2 launch franka_bringup multimode_franka.launch.py robot_ip_1:=<FRANKA_IP>`. Verify with `ros2 topic info -v` on the two arm topics.
3. **Rokoko**: both gloves and the coil on, calibrate in Rokoko Studio (both gloves must be worn even for right-hand-only use), stream to the Robot PC's LAN address, UDP port 14043.
4. **Cameras**: confirm the OAK-D MXIDs in `experiments/cfgs/cams/cube_sorting_task.yaml` match the live views. List them with `python3 src/ingress/oakd/oakd_ingress.py --no-depth` (add `--visualize` for previews).
5. **Teleop test** without recording: `ros2 launch experiments teleop_rokoko.launch.py`.
6. **Record**:
   ```bash
   ros2 launch experiments record_demonstration.launch.py \
     storage_base_path:="$HOME/<ws>/data/raw" dataset_name:=s03_2026-11-24_opA
   ```
   `dataset_name` is the session name: `s<nn>_<date>_<operator>`.
   A `keyboard_runner` terminal prompts through: move to init, start teleop, start recording, stop, save or discard. Raw files land in `<storage_base_path>/<dataset_name>/<timestamp>.h5`. Stop the teleop launch before starting this one; both start their own controller, retargeter and Rokoko ingress.
7. **Synchronise**:
   ```bash
   ros2 run logger syncronize_data.py data/raw/<session> --sampling_freq 10 --compress \
     --output_folder data/processed/<session>_10hz \
     --cfg_file "$(ros2 pkg prefix --share experiments)/cfgs/logger/datacollection_right.yaml"
   ```
   Processed files keep the raw file names. Without `--output_folder` the output goes to a sibling folder `<raw_folder>_processed_10hz_lzf/`. The script name really is spelled `syncronize_data.py`.
   The data layout (`data/raw`, `data/processed`, `data/datasets`, `manifest.csv`), dataset versions and the Hugging Face upload are described in `rwr_il/CLAUDE.md`, section "Data organisation and transfer"; the tool is `rwr_il/scripts/rwr_data.py`. APE (`ape_ui/` in this repo) records, processes, labels and uploads in this layout.
8. **Inspect**: `experiments/scripts/inspect_demonstration.py`, `plot_trajectories.py`, `visualize_videos.py`, or the myHDF5 website.
9. **Train** in `rwr_il` (see that repo's `CLAUDE.md`).
10. **Deploy**:
    ```bash
    ros2 launch experiments run_policy_inference.launch.py policy_ckpt_path:=/path/to/run/checkpoints/best_model.pth
    ros2 topic pub --once /model_inference_command std_msgs/msg/String "{data: start}"
    ros2 topic pub --once /model_inference_command std_msgs/msg/String "{data: stop}"
    ```
11. **Clean up**: deactivate FCI, lock the brakes (base light yellow), shut down the Rokoko laptop, unplug the gloves from power.

## Data contract

This is the chain that must stay consistent from recording to inference. Changing a name in one place breaks the others.

| Stage | File | Names |
|---|---|---|
| Camera names | `experiments/cfgs/cams/cube_sorting_task.yaml` | `front_view` (workspace), `wrist_view` → topics `/oakd_front_view/color`, `/oakd_wrist_view/color` |
| Recorded topics and HDF5 keys | `experiments/cfgs/logger/datacollection_right.yaml` | see below |
| Training keys | `rwr_il/srl_il/cfg/default/task/rwr_cube_sorting.yaml` | `side_view_images`, `wrist_view_images`, `qpos_arm`, `qpos_hand`, `actions_arm`, `actions_hand` |
| Inference mapping | `experiments/cfgs/inference_config_cube_sorting.yaml` | `camera_names: [side_view_images, wrist_view_images]`, obs and action topics |

Processed HDF5 layout (one file per demonstration, all arrays resampled to a common timeline):

| Key | Source topic | Shape per step |
|---|---|---|
| `observations/images/oakd_front_view/color` | `/oakd_front_view/color` | H×W×3 uint8 |
| `observations/images/oakd_wrist_view/color` | `/oakd_wrist_view/color` | H×W×3 uint8 |
| `observations/images/<cam>/intrinsics` | `/oakd_<cam>/intrinsics` | static |
| `observations/right/qpos_arm` | `/right/arm/end_effector_pose` | 7: x, y, z, qx, qy, qz, qw |
| `observations/right/qpos_hand` | `/right/hand/joint_position_from_motor` | 17 |
| `right/actions_arm` | `/right/arm/end_effector_pose_cmd` | 7 |
| `right/actions_hand` | `/right/hand/policy_output` | 17 |
| `observations/task_onehot` | `/task_description` (only if recorded with APE's Target panel on) | 3: red, blue, yellow |
| `timestamps` | | ns |

Raw recordings also hold diagnostics that are not copied into the synchronised files (no entry in `keys_and_topics`, so training is unaffected): `/right/hand/motor_current` (mA) and `/right/hand/motor_temperature` (°C), one value per hand motor, and from the Franka robot state `/right/arm/joint_position` (7 angles, rad) and `/right/arm/joint_torque` (7 torques, Nm). The robot state topic is recorded at most 100 times per second (`max_rate_hz` in `datacollection_right.yaml`); which of its fields are saved is set by `FRANKA_STATE_FIELDS` in `src/logger/bag2h5_converter.py`. Recordings from before 2026-11-21 16:00 do not have these groups. The sync script prints "No keys found" for the two hand topics; that is expected.

Images are sampled by nearest timestamp; poses are interpolated linearly with slerp for rotation; float arrays linearly. Synchronisation uses ROS receive times over the interval shared by all streams. It does not correct sensor latency.

## The inference node (`experiments/model_inference_node.py`)

- Control rate is hard-coded: `self.control_freq_hz = 10`. The handout requires this to match the data frequency, so if the data is resampled at another rate, change both.
- Observations older than `2 / control_freq_hz` (0.2 s), or more than 0.05 s in the future, cause the step to be skipped. The 0.05 s allowance (since 2026-11-25) exists because the NUC stamps the arm state about 1 ms ahead of the Robot PC's clock; before that, any negative age paused the step, and that was the cause of most pauses (239 of 281 logged pauses). The NUC's clock is not synced and drifts: 59–62 ms ahead on 2026-12-03, which exceeded the allowance (37 % of steps skipped in a live replay). Since then the node measures the offset from the arm-state messages (`ClockOffset`: median of stamp minus arrival time over the last 150 messages, logged at start and on every 10 ms change, not applied above 1 s) and corrects the arm-state ages with it, so they are the time since arrival. Syncing the NUC's clock is still the proper fix. The step is skipped and the policy state to be reset, with a "Policy output paused" warning. A slow GPU therefore shows up as stalls, not as slow motion. Since 2026-11-23 the node publishes one `Float32MultiArray` per policy step on `/policy_inference/timing` (also in preview): step time in ms, age of the oldest observation when the step was finished in ms, the allowed age in ms, 1 if the model ran in that step, 1 if the action was published. APE's policy card shows it as *Prediction time*. Not yet run on the Robot PC.
- Images are resized to `rgb_resize_size` (224×224) and scaled to [0, 1]. Any crop or rotation applied at training time must be mirrored in `rgb_process_dict` in the inference config.
- Arm observations whose `frame_id` differs from `arm_command_frame` (`world`) are rejected.
- The arm action's quaternion is rescaled to length 1 before it is sent (since 2026-11-26, `unit_pose`); only a quaternion of length outside 0.9–1.1 is rejected and pauses the policy. Lengths far below 0.9 (e.g. 0.51, Ohm on 2026-12-03) came from the plans' quaternions flipping between q and −q near w = 0 (gripper pointing down); since 2026-12-03 rwr_il aligns every predicted quaternion to the sign of the measured one (`PolicyTranslatorRelative2Absolute._translate_single`). Before, any length off by more than 0.001 was rejected, and the temporal ensembling (averaging chunks number by number) produced such lengths in 5–10 % of steps: each one paused the arm and reset the policy (measured in the evaluated runs of 2026-11-25, worst for Diffusion Policy, whose new plan takes longer than one step).
- Actions are published on `/policy_inference/actions_arm` and `/policy_inference/actions_hand` always, and relayed to the real controllers unless `preview:=true`. Use preview first with a new checkpoint.
- Commands on `/model_inference_command`: `start`, `stop`, `reset`, `init_arm`, `quit`; `start red` / `start blue` / `start yellow` with the colour switch.
- `log_images:=false` (launch argument and node parameter, since 2026-11-30) keeps the camera images out of the run's log; actions, states and debug values stay, and the file gets the attribute `images_logged`. `recovery_dataset:=<session>` (with `storage_base_path:=`) also starts the Rokoko ingress, the retargeter (disabled), the arm teleop node (paused) and the logger: APE's teleop recovery mode (`ape_ui/recovery.py`, `ape_ui/README.md`).
- Colour switch (since 2026-12-04, branch `colour-switch`): `red_policy_ckpt_path:=` loads a second policy, run by `start red`; `start` runs `policy_ckpt_path` as before. APE decides from the workspace camera at Start policy (`ape_ui/colour_switch.py`): red cube → red policy, anything else or unclear → the all-colour policy. The inference log folder is named after the policy that ran. Since 2026-12-07 also `blue_policy_ckpt_path:=` and `yellow_policy_ckpt_path:=` (`start blue`, `start yellow`), chosen in APE's Demo day card: a colour with its own policy runs it; a colour without one, or an unclear picture, runs `policy_ckpt_path`. With three or more policies loaded the node shares their frozen DINOv2 image backbones (`share_frozen_backbones`: backbones compared weight by weight, then one object for all; actions identical on the CPU), since each policy otherwise holds about 2.4 GB of the GPU's 8.1 GB; one or two policies load as before.
- Failed-grasp check (since 2026-12-07, branch `grasp-fail-reset-ape`, off by default, not yet tried on the robot): done by APE alone, the node is unchanged. APE reads `/policy_inference/actions_hand` and `/right/hand/motor_current`, counts failed grasps (`ape_ui/grasp_watch.py`: a hand closing without the thumb-motor current of a held cube) and after N in a row sends `stop`, runs the Operate card's *Move to center* and sends `start` again (`GraspGuard` in `ape_ui/server.py`); the evaluated run and the Demo day run go on as one run. Set in the policy card or the Demo day card when the launch starts. See `ape_ui/README.md`, *Failed-grasp check*.
- `init_arm` only works with `allow_arm_init:=true` and `arm_init_pose:=[x,y,z,qx,qy,qz,qw]` (unit quaternion, `world` frame). It moves at most 2 mm and 0.015 rad per step and times out after 90 s.
- Open hand for the next policy run (since 2026-12-06, APE, not the node): *Move to center* (Operate card, policy card's `init_arm`, Demo day card) also switches the hand motors on and sends `hand_open_pose` from `experiments/cfgs/inference_config_cube_sorting.yaml` (17 joint angles, rad) to `/right/hand/policy_output` during the move; with a live policy launch up, the hand then stays powered and open until *Start policy* (`HAND_OPEN_HOLD_S`, 2 min, then relaxed for cooling). Reason: APE switches the hand motors off after every run, so runs started with the hand wherever it went limp (closure 0.12-0.52). Remove `hand_open_pose` to switch it off (read at each move). Test: `ape_ui/tests/test_hand_open.py`.
- Every run is logged to `inference_logs/<run>-<ckpt>/<time>.hdf5`, relative to the launch directory. The logs hold every step's input images (about 1.4 GB per minute). Since 2026-11-28 APE's *Upload to the Training machine* (`ape_ui/eval_upload.py`) deletes a run's log once the run is verified there with its `policy_log.h5` (the log without images); preview starts are not deleted. Since 2026-12-03 it also deletes the verified run's videos (`oakd_*.mp4`) and their player copies (`work/eval_previews/<run id>/`) from the Robot PC; `trial.json`, `signals.h5` and `policy_log.h5` stay (`--keep-videos` turns it off).
- The chunk-to-action strategy (temporal ensembling and its parameters) lives in the training config saved next to the checkpoint, under `algo_cfg.policy_cfg.policy_aggregator_cfg`. Editing that `config.yaml` on the Robot PC changes it without retraining.

## Known gaps and traps

- The Quick Guide's sync command omits `--cfg_file`, which falls back to `datacollection_default.yaml` (a bimanual superset). Pass `datacollection_right.yaml` explicitly.
- The Quick Guide's inference command omits `policy_ckpt_path`, which is required.
- The MXIDs committed in `cube_sorting_task.yaml` are the course station's. Confirm them on the actual station; `.gitignore` excludes `local/` for station-specific copies, passed as `oakd_config:=`.
- Raw recordings hold uncompressed images and are large. `*.h5` is git-ignored.
- The logger writes each raw file as `<name>.h5.part` and renames it to `.h5` when complete (since 2026-11-25), because APE's processing and upload jobs may run during a recording (at `nice 19`). Tools that read raw files must only take `*.h5`. A leftover `.h5.part` is a save that failed midway. Since 2026-11-29 APE refuses to stop the recording launch while a save runs (`_logger_saving` in `ape_ui/server.py`: APE state *saving*, or a `.h5.part` written to in the last 60 s); the page offers *Stop anyway?*.
- Live archive (`live_archive:=true` for `record_demonstration.launch.py` and recovery mode, APE setting `live_archive`; off by default, since 2026-12-03): the logger encodes the cameras into `<data>/archive/<session>/` while recording (`src/logger/live_archive.py`) and writes no raw `.h5`; only the other topics go through the bag. The archive is the same as `encode_archive.py` makes from a raw file (`tests/offline/test_live_archive.py`), with `"live": true`; it stays `<demo>.archive.pending.json` until APE has copied the `.meta.json` in. Without it a recording needs about 11 GB free per minute until saved (5.6 GB/min raw, written twice during the save). See `ape_ui/README.md`, Video archive.
- The keyboard runner's software pause holds the last targets. It is not an emergency stop.
- After a Franka reflex, restarting the controller is not enough: it fails with "Robot is in command error state". Press and release the black stop button, then start the controller again.
- `ape_ui/run.sh` must be started with its full path; a relative path makes it look for `server.py` in the workspace.
- The bonus subtask's target-colour command (branch `task-command`, 2026-11-28): APE's *Target command* panel (off by default) publishes `red`/`blue`/`yellow` on `/task_description`; `datacollection_right.yaml` records it and synchronises it into `observations/task_onehot` (vocabulary and parser: `src/common/task_command.py`); the inference node feeds it to policies whose `config.yaml` has `task_command.enabled: true` (rwr_il). It is a one-hot over three colours, not free-text language conditioning. String messages are stored one dataset per message since then; bags from before had a single `description` dataset that broke on the second message. Since 2026-11-30 the panel has a cube tracker (`ape_ui/place_detect.py`: wrist camera + hand command; cube in the hand, and whether a hand opening placed the target cube) and *Auto next* (off by default), which sets the next random target when the cube was placed. The same rule and thresholds are in rwr_il `scripts/cube_track.py`; change both together. See `ape_ui/README.md`, Operate card.
- Retargeter setting variants (fit2, fit4, fit4_thumb2, fit5), their backups and the offline comparison script are in `~/rwr_humble_ws/retargeter_fits/` on the Robot PC; which one is live is in `handoff/ROBOT_PC_STATE.md`.
- The retargeter is tuned through `experiments/cfgs/retargeter/*.yaml` with `ros2 launch experiments retargeter_config_helper.launch.py` (hot reload needs `--symlink-install`). See `src/retargeter/README.md`.

## Where to look

| Need | Path |
|---|---|
| Launch files | `experiments/launch/` |
| Camera, logger, retargeter, inference configs | `experiments/cfgs/` |
| Arm teleop from the glove wrist pose | `experiments/run_teleop_rokoko.py` |
| Relay to the NUC's ROS 1 impedance controller | `experiments/ros1_impedance_relay.py`, `experiments/ROS1_IMPEDANCE.md` |
| Demo day card (graded runs: presets, checks that never block, run timer, scoreboard; either controller) | `ape_ui/demo_day.py`, `ape_ui/README.md` section *Demo day card* |
| Recording and HDF5 conversion | `src/logger/logger_node.py`, `src/logger/bag2h5_converter.py` |
| Resampling | `src/logger/syncronize_data.py` |
| Hand driver, tensioning, calibration | `src/hand_control/`, `src/hand_control/README.md` |
| Retargeter | `src/retargeter/` |
| Offline tests | `tests/offline/` |

Course sources: handout and wiki at `https://snowy-sandpaper-358.notion.site/RWR26-Task-2-Cube-Sorting-with-IL-41abcc457b58819d824ee01a8a512a19` (JavaScript-rendered; a plain fetch returns an empty page).
