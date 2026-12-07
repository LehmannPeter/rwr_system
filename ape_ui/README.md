# APE UI (RWR station dashboard)

A local web page for the RWR26 Task 2 station: start and stop the NUC controller, the
teleop launch and the recording launch, read their logs, see the robot status, and run
teleop and demo recording with buttons instead of the keyboard runner.

**The page is not a safety stop.** Keep a person at the black stop button.

## Start

```bash
~/Projects/rwr_system/ape_ui/run.sh
```

Then open <http://localhost:8765> in the browser on this laptop. Leave the terminal open.

On a new machine, set the robot's address once. It is station-specific and stays out of git
(`local/` is git-ignored); *Start controller* and the *Franka Desk* button both read it:

```bash
mkdir -p ~/Projects/rwr_system/ape_ui/static/local
echo '{"robot_ip": "<address from the course wiki>"}' > ~/Projects/rwr_system/ape_ui/static/local/station.json
```

## Use

1. **Franka controller (NUC):** press *Start controller*, type the NUC password into
   the box that appears and press Enter. The page enters the container, checks that no
   old controller is running, and launches the controller. The login stays open, so a
   restart after a reflex or stop-button press needs no password: *Restart controller*
   does stop and start in one click, and pauses teleop first if it is still running. It
   is refused while the black button is still pressed.
2. **Station launch:** press *Start launch*. It starts the gloves, retargeter, hand, arm
   teleop, both cameras and the logger. Nothing is recorded until you start a recording.
   *Hand only* starts just the gloves, the retargeter and the ORCA hand, to try the hand
   without the arm: no arm teleop, cameras or logger, and step 1 is not needed. Then use
   *Start hand teleop* in the Operate card.
3. **Operate card:** replaces the keyboard runner. Do not run the keyboard runner at the
   same time.
   - *Start teleop* (hold your hand still): teleop without recording. Then *Start
     recording* when ready, or *Pause teleop*.
   - *Start teleop + recording*: starts both at once.
   - *Stop recording and pause*, then *Save demo* or *Discard*. Wait for the save to finish.
     While the logger is saving (converting the recording to `.h5`), the station launch's *Stop* is
     refused: stopping would kill the conversion and lose the demo (two were lost that way on
     2026-11-28). It also counts as saving when a raw `.h5.part` was written to in the last 60 s, so
     a save APE lost track of is protected too. *Stop anyway?* forces it. Closing the server waits up
     to 10 min for a running save before it stops the launch (since 2026-11-29).
   - *Demo labels* (top of the inputs column): *Cube colour* (red, blue, yellow, mixed),
     *Arena pose*, *Cube cell*, *Cube orientation* (c0, c1, c2). They stay as set until changed. Each saved demo gets a row in
     `data/manifest.csv` with them (the Save button shows the colour it will write).
   - *Placement guide*, above the labels, **off by default** (`placement.py`, `static/placement_view.js`). It shows
     where to put the cube before a demo and keeps a map of where the cubes have been. Nothing is painted into the
     camera images: the overlay is drawn by the page over the Live view's workspace image.
     - *Single P&P*: choose the cube colour and where: *Foot of surface* or *On surface* (then also the surface;
       targets about 4 cm apart along that edge, the second round in between), or *On wood* (the least covered cell
       of the wooden floor for that colour). A dashed square in the workspace image is the target, turned the way
       the cube should lie; it turns green when the cube is within 1.5 cm. The target moves on when the demo is
       **saved** and stays when it is discarded. *Back*, *Skip* and *Restart plan* move it by hand. The demo labels
       (colour, orientation, cube cell such as `foot yellow 3`) follow the target.
     - *Recovery*: the same targets, plus the failed hand pose to start the demo in (*Cube under thumb*, *Cube under
       4 fingers*, *Cube at fingertips*).
     - *Continuous run*: no targets. While a recording runs, every place where the cube comes to rest is logged.
     - The map has four layers: *Plan* (targets, this session), *All* (every known grasp of this colour within one
       cell width: sessions s02-s18 from `placement_history.json` plus the log), *Guided* (the log only), *Misses*
       (failed policy attempts of the last analysed evaluation day).
     - A cube on the surface of its own colour, and often one touching its foot, is not found by colour. Press
       *Point at the cube* and click on it in the workspace image, or record anyway: the demo is then logged
       without a measured position.
     - The arena is found from the four edges where the surfaces meet the floor. The arm usually covers one edge;
       that edge is carried along with the visible ones (a shift, not a turn: after turning the arena, move the arm
       so that the camera sees every edge once). The panel names the edges it has not seen lately.
     - Stored: one line per placement in `data/placements.csv`, and `placement` in the demo's `.meta.json` (target,
       measured position in arena cm, how far off). Arena cm: x from the white edge to the red edge, y from the blue
       edge to the yellow edge. The floor size is an estimate (26 x 33 cm); after measuring it, set
       `"arena_floor_cm": [white-to-red, blue-to-yellow]` in `static/local/station.json` and restart APE.
     - Checked on the Training machine only (2026-11-30): `tests/test_placement.py`, and the detection on the first
       frames of 135 recorded single relocations (arena found in all, cube in 104). Not yet run with the cameras.
   - *Target command (bonus 2.3)*, above the labels, **off by default**. Off: nothing is published and
     recordings have no command, exactly as before. On: APE publishes the target colour as plain text
     (`red`, `blue`, `yellow`) on `/task_description` 5 times per second, the logger records it with every
     demo, and the synchronisation turns it into `observations/task_onehot` (one-hot per frame, the last command
     before each frame). The large coloured field shows the current target.
     - *Random* (default): APE picks the target among the colours ticked *In arena*, balanced over the colours
       (each pick comes from the colours picked least so far, up to one more), on *Next random* (key N) and
       after every saved or discarded demo. *Manual*: only the colour buttons (keys 1, 2, 3) change it. The
       colour buttons and Next work in both modes.
     - Recording, and *Start teleop + recording*, are refused while the panel is on and no target is set.
       The panel can only be switched on or off between recordings.
     - Change the target only with the hand empty, right after a release, and pause about a second before
       reaching for the new cube. Both gloves are worn, so the second person presses the keys or buttons.
       A change while the finger bars show the hand more than half closed is accepted but flagged in a message
       and in the log. Keys work whenever no text field has focus.
     - Each saved demo's `.meta.json` gets `task_command`: the colours in the arena, the mode and every change
       (seconds since the recording started, colour, how it was made, how closed the hand looked). The recorded
       topic is what training uses; this log is for checking.
     - *Cube tracker* (line under the mode row, since 2026-11-30): from the wrist camera and the hand command,
       about 10 times per second while the panel is on and a launch runs (`place_detect.py`). It shows the colour
       of the cube in the hand while the hand is closed, and what the last hand opening was: *placed* (the target
       cube, opened over the surface of its colour: that colour fills at least 20 % of the wrist image), *wrong
       cube*, *opened away from its surface* (dropped or put down) or *no cube in the hand* (an empty closing, a
       near-miss), with counts of placed and not placed.
     - *Auto next when the cube is placed* (off by default, Random mode only): on *placed*, APE sets the next
       random target at once, without a click; the change is logged with source `auto`. After any other opening
       the target stays, so a failed attempt is retried with the same colour. *Next random* (N) stays as the
       fallback for a release the tracker misses. It works during teleoperation and during a policy run, where
       it makes a 2.3 run hands-free. Replayed on the recordings s19 + s20: 93 of 95 releases were seen as
       placed and none of the 3 failed attempts; not yet measured on policy runs, so watch the first runs.
       With Auto next the command changes at the release, about 1.4 s earlier than by hand in s20.
     - On/off, mode, Auto next and *In arena* are kept in `~/.ros/ape_ui_settings.json` (next to *After stopping a recording*).
     - A policy trained with the command (rwr_il `task_command.enabled=true`; card 4 says *Takes the
       target-colour command*) is only started while the panel is on with a target set. The inference node
       reads the command from the same topic, pauses while it is missing, older than 1 s or names no single
       colour, and starts a new plan when the target changes. Changing the target during a policy run is the
       way to command it. Each evaluated run stores `target_at_start`.
   - The hand motors are only powered while teleop runs or the arm moves to a pose. They
     switch off when you pause, and after the launch has started, so they can cool down;
     the fingers are limp then. The *Hand motor torque* switch overrides this.
   - *Arm motion scale*: Accurate makes the arm move 60% of the glove motion. It can only
     be changed while paused.
   - *Reverse arm directions* (off by default): turn it on if the arm moves opposite to
     the hand. It turns the glove directions by 180 degrees about the vertical axis, so
     sideways and forward/back reverse together and up/down stays. It can only be changed
     while paused with no unsaved demo, and applies from the next *Start teleop*. Stored in
     `~/.ros/teleop_coil_adjust_right.json` (`yaw_deg`), which the teleop node reads at
     every resume; another angle can be written into the file by hand. Each saved demo's
     `.meta.json` records it as `glove_direction_yaw_deg`.
   - *Hand follows glove*, *Hand motor torque*.
   - *Custom pose*: bring the arm to the pose you want, pause, and press *Set*. *Move to
     custom* then returns the arm to it. The pose is
     stored in `~/.ros/teleop_start_pose_right.json`; delete the file to forget it.
   - *Center pose*: *Move to center* brings the arm to 45 cm forward, centred, 40 cm up,
     palm down (teleop node parameter `center_position`). It also works without the station
     launch: APE then starts the arm teleop node on its own (`ape_arm_mover`, process
     `mover`), which publishes arm targets only during a move. APE stops it before it starts
     a station launch, which brings its own teleop node. Only the Franka controller is needed.
   - *Drop poses* (since 2026-11-30; height and heading changed 2026-12-01): *Red*, *Blue*, *Yellow*
     move the arm to where the hand opened over that colour's surface, on average: measured hand
     position at the release, arena pose a0 demos of s02–s20 (red 589, blue 374, yellow 352
     releases), at that height (no raise: it was 4 cm higher until 2026-12-01). The hand is
     horizontal (palm down) and turned about the vertical axis to the operators' mean heading at
     the release: red 0° (measured +5.4°, set to 0), blue +53.1°, yellow −16.9° from the world x axis (circular mean of
     the hand's forward axis on the floor; spread sd 9°, 16°, 13°). The operators' tilt at the
     release (median 10°, 14°, 39°) is left out on purpose, and the center pose's yaw correction
     does not apply. Teleop node parameters `drop_<colour>_position`, `drop_<colour>_yaw_deg` and
     `drop_raise` (0); `DROP_POS` and `DROP_YAW_DEG` in `server.py` must match. Watch the first
     move to each pose: the hand now ends at the release height, close above the surface. Like
     *Move to center*, they also work without the station launch.
   - *After stopping a recording*: Stay, Center, Custom, Red, Blue, Yellow or *Label colour*
     (the drop pose of the demo's *Cube colour* label; with no label or `mixed` the arm stays,
     and the page says so). With anything but Stay the arm moves there by itself as soon as
     the recording has stopped (the fingers stay powered until it arrives). The choice is
     remembered (`~/.ros/ape_ui_settings.json`).
   - *Keep recording after Stop* (since 2026-11-30; on by default since 2026-12-01, switchable): with it on, *Stop
     recording and pause* starts a 2.0 s countdown (`stop_tail_s` in the settings file,
     0.5–10 s); teleop and the recording go on and stop by themselves, then the after-stop
     move starts. Keep moving naturally during it: the tail is the continuation of the last
     moves before the press, so those moves get real future action targets, and the recording
     does not end on the slow-down before a stop. A second press (*Stop now*) stops at once.
     The demo's `.meta.json` gets `stop` (`stop_pressed_at_s`, `tail_s` = how long the logger
     ran after the press) and `manifest.csv` gets `tail_s` (rwr_il `scan --tail-s`). Datasets
     keep the tail: a training window is 1 observation frame + 20 target frames (2 s), so an
     episode's last 2 s are never sampled as observations and serve as targets only; the
     2.0 s default is exactly that (a longer `stop_tail_s` makes the first part of the tail
     observations too). Keep moving during the tail: idle trimming removes motionless
     frames at the end of an episode, so a still tail is lost as targets. `rwr_data.py build
     --cut-tail` and `build_fast_cycles.py --cut-tail` drop it instead. Needs rwr_il with the
     `tail_s` column (branch `manifest-columns`) on this PC and on the Training machine: with
     an older rwr_il the demo is still registered, and the page says that its tail length is
     not in `manifest.csv` (it stays in the `.meta.json`).
   - After reaching the position, each move spends up to 4 s settling: the arm on its own
     stops several degrees short in rotation (soft orientation control against joint
     friction, measured at about 7 degrees on 2026-11-19), so the teleop node nudges the
     command until the hand is within 1 degree of the target (node parameters
     `move_settle_*`; `move_settle_time: 0` switches it off).
   - All these moves only work while paused. The arm travels smoothly at about 10 cm/s and
     turns at about 30 degrees per second; *Stop move* halts it. Keep clear.
   - *Start teleop* needs the Franka controller running and the robot Ready.

4. **Live view:** both camera images (they run with the recording launch), one bar per
   finger (bar = measured, line = commanded, right = closed), the hottest hand motor, the
   arm position and its path seen from above (cleared at the start of each recording).
   *Hand details*, *Arm details* and *Other details* open on click and stay open:
   all joint values, motor currents and temperatures, arm pose commanded against measured,
   joint torques, external force, contact flags, stream rates and gaps, running nodes.
5. **Recorded demos:** lists every demo of a session with its size, check result and transfer state.
   Since 2026-11-26 nothing is synchronized (processed) on this PC; the Training machine makes the 10 Hz files from
   the video archive.
   - **In the background** (`background.py`), as soon as a demo is saved: its raw file is encoded into the video
     archive, one demo at a time, at the lowest CPU priority (`nice 19`), between recordings. Once nothing
     is left to encode, each raw file is checked (`experiments/scripts/inspect_demonstration.py`: required streams,
     gaps, timing, trajectory plot). Encoding comes first because the transfer needs it. Nothing runs while a policy
     runs or an evaluation is recorded (an encode in progress is stopped and redone later), nor while a card-3 job
     runs. Since 2026-12-03 encoding, copying and checking also go on while a demo is recorded, reviewed or saved
     (the team saw no CPU problem, and raw files waiting for a pause filled the disk). `APE_ENCODE_WHILE_RECORDING=0`
     brings back the old hold: the running task is suspended right before the logger starts and continues right
     after the save or discard (gaps of 0.1–1.8 s were seen in s04 and s10 with no encoding running, so the hold
     does not prevent them). A demo whose encoding failed is shown as *encoding failed* and not retried in the background (the next
     transfer tries again). The logger saves each demo as `<name>.h5.part` and renames it when complete, so a
     half-written file is never read. Log: `~/rwr_humble_ws/work/ape_background.log`. Not yet measured on a real
     recording.
   - **Each demo is copied as soon as it is encoded** (also in the background, before the next encode): only that
     demo's archive files (about 350 MB for a 3-minute demo) are copied and verified, plus `manifest.csv`, and the
     after-transfer step is started on the Training machine (`archive_job.py transfer --no-encode --demo <demo>`).
     It is suspended during a recording like the encode. It takes demos never sent before: no check yet, or only
     checks made before any transfer sent them (`verified.copied` false in the demo's status, e.g. a *Clear* that ran
     while the demo still waited to be encoded; since 2026-11-28, before that such a demo was never copied). A copy
     that did not verify (network down, a file that differs there) is tried again after 10 min, at most 3 times per
     APE run, then left to *Transfer new demos*. Needs `archive_host`; off with `"archive_copy_each_demo": false` in
     `station.json`. So at the end of a session usually nothing is left to copy.
   - *Discard* (next to *View*) sets `keep` to `discard` in `manifest.csv`; *Undo* sets it back to `keep`. A
     discarded demo is not encoded, copied or checked (an encode of it in progress stops), and *Clear* deletes its raw
     file even if it never reached the Training machine. If it is already there, `manifest.csv` is sent again at
     once: the merge there takes the Robot PC's `keep` value, so it is left out of dataset versions, and its archive
     stays there (Undo brings it back the same way).
   - *View* plays a demo (both cameras, with a slider) straight from its raw file, so a demo can be viewed the
     moment it is saved. A demo whose raw file is gone but whose archive is still here plays from the archive
     (decoded on the server: browsers cannot play 4:4:4 video); that is the case after *Clear*, which keeps the
     archive.
   - *Transfer new demos* copies the session's archives and `manifest.csv` to the Training machine and verifies them
     there (see "Video archive and transfer" below). If a demo is being encoded, it starts right after that demo;
     anything not encoded yet is encoded by the transfer job first. The column *Archive / Training machine* shows per
     demo: waiting to encode, encoding with a progress bar, encoded, encoding failed, copying, not verified,
     verified, verified + HF, cleared here, discarded, and a bar above the table shows how far the session is
     (encoded counts 80 %, verified 100 %; discarded demos do not count). Hover for details (PSNR of the archive
     check, which file differs). Discarded demos are neither encoded nor copied by the transfer.
   - *Clear transferred demos* deletes the raw (and any old processed) files of the demos marked
     *verified* (course rule: clear the Robot PC after each session). Before deleting it compares
     every archive file with the Training machine again, byte for byte; a demo that does not match is
     kept. Discarded demos lose their raw file too, copied or not (a never-copied one is then gone for good, shown as
     *deleted here*). The archive (about 2 MB per second of recording, 350 MB for a 3-minute run; cleared demos can
     still be viewed), `<demo>.meta.json`,
     `manifest.csv` and the check results stay. Archives therefore pile up in `data/archive/`; a way to delete
     those older than N days is planned, not built yet.
6. **Recalibrate hand at next start** (in *Hand details*): moves the calibration file to
   `~/rwr_humble_ws/hand_calibration_backups/`, so the hand calibrates itself when the
   next launch starts. Only possible while no launch is running. Do this only for a
   reason: demos from before and after a recalibration differ slightly.

7. **Run a policy** (card 4): runs a trained policy with `run_policy_inference.launch.py`.
   - Put each training run into `~/rwr_humble_ws/policies/<run>/`: its `config.yaml` and
     `checkpoints/*.pth`, in the layout `rwr_il` writes under `runs/`. Choose *Run* and
     *Checkpoint* in the card.
   - Stop the station launch first: the policy launch starts the cameras and the ORCA hand
     itself (the hand moves to neutral).
   - *Start preview*: the policy runs, but nothing is sent to the arm or the hand. The Live
     view shows what it would command (dashed line, ring, finger marks). Do this first with
     every new checkpoint; the card remembers which checkpoints were previewed.
   - *Start live*: the policy's outputs go to the arm and the hand once *Start policy* is
     pressed. Both steps ask for confirmation.
   - *Start policy* / *Stop policy* (also the big button in the Operate card, with a timer),
     *Reset policy state*, and *Move to center* (next to *Stop*): since 2026-11-25 the same
     move as in the Operate card (smooth, about 10 cm/s, with settling), through the arm
     mover, so it works with or without a policy launch. It is refused while the policy
     drives the arm, and *Start policy* is refused while the arm moves. While moving the
     button reads *Stop move*. (Before, the button only existed in a live launch and the
     inference node drove the arm with `init_arm` at about 2 cm/s; that path is still in
     the node and the page uses it only with a server from before this change.)
   - **Colour switch** (since 2026-12-04, `colour_switch.py`), for graded runs of subtask 2.2 (one cube, colour chosen
     at random before the run, nobody may tell the policy the colour): tick *Colour switch* and choose the red policy's
     *Run* and *Checkpoint*; the selection above is the all-colour policy. The launch loads both
     (`red_policy_ckpt_path:=`). At *Start policy* APE looks at the workspace camera for 0.5 s (5 images; up to 1 s
     if unclear) and starts the red policy for a red cube (`start red`), the all-colour policy for a blue or yellow
     cube, an unclear picture or no camera image (`start`). While the launch waits, the card shows what the camera
     sees now and which policy would start; while a policy runs, what was seen and which one runs. Each evaluated run is
     kept under the policy that ran, with `colour_switch` in its `trial.json` (colour, votes, images, seconds, the
     pair) and `switch_colour` / `switch_policy` in `trials.csv`. A start from a terminal (`ros2 topic pub ... "start
     red"`) is recorded too, but without a camera decision. Not with policies that take the target-colour command.
     Detector tested on 253 robot trials and 600 demos: no wrong colour; the normal trials 136 right, 1 unclear (red
     cube, so the all-colour policy). It assumes the arena at its marked position. Test: `tests/test_colour_switch.py`.
     **Blue and yellow specialists (since 2026-12-07, Demo day card only):** subtask 2.2's preset has an optional
     policy *for a blue cube* and *for a yellow cube* next to the red one (`blue_policy_ckpt_path:=`,
     `yellow_policy_ckpt_path:=`, `start blue`, `start yellow`). A cube whose colour has its own policy starts that
     one; a colour left on "choose…", an unclear picture and a missing camera image start the first policy (the
     all-colour one). Any of the three may be left out. `procs.inference.specialists` in `/api/status` lists what
     the launch loaded. With three or more policies in one launch the inference node shares their frozen DINOv2
     backbones (`share_frozen_backbones` in `experiments/model_inference_node.py`; identical actions, checked on
     the CPU with Ohm, Poincare and Roentgen), because four separate policies need about 10 GB and the GPU has 8.
     The policy card (card 4) still only offers the red policy, but shows what a launch from the Demo day card loaded.
   - **Failed-grasp check** (since 2026-12-07, off by default): *Back to the center pose after N failed grasps in a
     row* (off, 2-6), read when the launch starts live. **APE does it alone; the inference node is unchanged and is
     told nothing.** APE reads the policy's hand output (`/policy_inference/actions_hand`, one message per policy step)
     and the thumb motor's current (`/right/hand/motor_current`) and counts failed grasps: a hand closing in which the
     thumb motor never drew the current of a held cube, or lost it well before the opening (`grasp_watch.py`). After N
     in a row it does what a person would do in the page (`GraspGuard` in `server.py`): *Stop policy*, *Move to center*
     (the Operate card's smooth move, about 10 cm/s, hand open), *Start policy* again with the same policy (with the
     colour switch: the one that ran, the camera is not asked again). That takes about 4-5 s for a 20 cm way back.
     Meanwhile the evaluated run and the Demo day run go on as **one run** (clock, live count, recording), and
     *Start policy* is refused. *Stop policy*, *Stop run* or stopping the launch end it: the move stops and the policy
     is not started again; so does the end of the TA's time in a Demo day run. If the move is refused (robot not
     ready, pose unknown), the policy is started again where the arm is. The card says what the check is doing, how
     many grasps failed in a row and when the arm was sent back; a red note appears when no motor currents arrive
     (then no grasp is judged and nothing ever happens). The run's `trial.json` gets `grasp_fail_reset` (N),
     `grasp_returns` (`at_s`, `took_s`, `result`, `inference_log`) and `grasp_counts`. The node begins a new log
     file at every start, so a run with a move back has more than one inference log: `inference_log` is the first,
     the later ones are in `grasp_returns`; *Upload to the Training machine* handles only the first (the others stay
     on this PC). Not in preview, not in teleop recovery mode. It does not see a pass over the cube without closing
     the hand. On the 395 saved robot runs (up to 2026-12-07) the rule would have acted in 74 runs with N = 3 and in
     45 with N = 4, but within the first 30 s of a run only in 25 and 9. After three failed grasps in a row the next
     one held the cube in 36 % of cases (75 % overall).
     **Not yet tried on the robot.** Tests: `tests/test_grasp_watch.py`, `tests/test_demo_day.py`.
   - APE stops a live policy by itself when the robot leaves Ready (reflex, stop button,
     controller gone), so no targets pile up for the next controller start. Stop policy
     makes the arm hold its last target; it is not a safety stop.
   - **Checks** compare the station with the run's training data. The run's `config.yaml`
     names the dataset version (`dataset_name`); its demos are listed in
     `data/datasets/<version>/version.csv` and their settings in `raw/<session>/<demo>.meta.json`.
     Compared: control rate of the inference node against the demos' sampling rate, Franka
     end-effector and load parameters (read live from the robot), hand calibration and hand
     config, whether all demos were recorded with the same settings, observation and action
     names, which topic feeds which policy input, image size and cropping, the arm's distance
     from where the demos start, graphics card, and whether the checkpoint was previewed.
     A failed check ("does not match") blocks a live launch and a live policy start until it
     is confirmed in the page; a preview is always possible.
   - Each policy start is logged by the inference node to `~/rwr_humble_ws/inference_logs/`,
     with both images in every step (about 1.4 GB per minute, estimated from the node's code).

8. **Evaluate policy** (card 5): every live policy run is recorded and its placed cubes are
   counted, to compare checkpoints by numbers. The card does not start or stop anything and has
   no settings or buttons to press during a run.
   - A run is evaluated from *Start policy* to *Stop policy* in card 4 (or until the robot
     leaves Ready, or the policy launch stops). There is no time limit. Preview runs are not
     evaluated.
   - The cubes placed on the surface of their own colour are counted **live** from the workspace
     camera (`eval_detect.py --live`, a helper process at low priority that gets 10 frames per
     second). Card 5 shows the count next to the run's time. The helper runs whenever a policy
     launch runs, also in preview and before the policy is started, so the tracking can be tried
     by hand: put the cube on its surface and watch the count.
   - **Live view:** while the helper runs, the workspace image shows what it sees: the floor's
     outline (white), a ring on the cube (green while it is at its surface), the cube's path of
     the last 2.5 s, and the count. If the outline does not sit on the floor or the ring is not
     on the cube, the count cannot be right.
   - When the run has ended, the saved workspace video is counted once more (about 15 s for a
     3 minute run; the next run can be started meanwhile). The live count stays the result; if
     the recount gives another number, the run is marked with * and *Open* shows both.
   - Saved per run in `data/eval/<policy run>/<checkpoint>/<date-time>/`, for example
     `data/eval/Ampere_20261121-180315_s01_v1_act/best_model/20261125-114115/` (the grouping of
     `inference_logs/`; the checkpoint is its file name without `.pth`; the date-time is the run id
     and unique over all policies): `trial.json` (policy, placements found, result, `folder`),
     `oakd_front_view.mp4` and `oakd_wrist_view.mp4` (10 frames per second, video time = run
     time), and `signals.h5` with every stream APE receives: measured arm pose, arm commands, the
     policy's arm and hand outputs, measured hand joints, hand commands, hand motor currents and
     temperatures, Franka joint angles, velocities, torques and external force, robot mode, and
     the policy's step timing. `data/eval/trials.csv` has one row per run.
     Runs saved before 2026-11-26 lay directly in `data/eval/<date-time>/`: APE moves them into
     the grouped folders when it starts (renames only), or by hand:
     `python eval_trials.py migrate <data>/eval`.
   - **Upload to the Training machine** (button above the list of runs): copies every saved run
     and `trials.csv` to `<archive_data_root>/eval/` on the Training machine, in the same folders,
     and compares the checksums there (`eval_upload.py`; ssh and rsync settings are the ones of
     the demo archive, `archive_host` etc. in `static/local/station.json`). Videos and
     `signals.h5` are sent once and never overwritten there; `trial.json` and `trials.csv` are
     replaced when they changed here (notes, corrected counts). The column *Uploaded* shows per
     run: *yes*, *changed since* (upload again), *not verified* (a file is missing there or has
     other content; see the log in card 3) or *no*. Nothing is deleted on the Training machine.
     Since 2026-12-03 the upload **deletes the videos of every verified run from this PC**, with
     their player copies in `work/eval_previews/` (about 200 MB per run; the disk was full on
     2026-12-03). It skips a run while APE is still counting placements from its video.
     `trial.json`, `signals.h5` and `policy_log.h5` stay, so the list, counts and notes still work.
     Watching a run and recounting it from the video no longer work here, so watch and correct a
     run before uploading it. The videos are in `<archive_data_root>/eval/` on the Training
     machine. To keep them, run `eval_upload.py` by hand with `--keep-videos`. The button is off
     while a policy runs or another job of card 3 runs.
   - **Video settings.** APE encodes the two videos while the run is recorded, with the video
     settings of the demo archive (`DEFAULT_VIDEO_ARGS` in `src/logger/video_archive_common.py`:
     H.264 4:4:4, CRF 12, preset medium), at 10 frames per second. A run has no raw images, so
     there is no compression step before the upload. Measured on the Training machine with one
     minute of real 960×540 frames per camera: about 79 MB per minute for both cameras, 45 dB
     PSNR, and about one CPU core while recording (not measured on the Robot PC). The encoders
     run at `nice 10`, so the policy gets the CPU first; if they fall behind, frames are left out
     and counted in `video_frames_lost` (`trial.json`). `APE_EVAL_VIDEO_PRESET=veryfast` cuts the
     CPU time to a third for about 1 dB less. Runs of 2026-11-25 have the earlier settings
     (4:2:0, CRF 20, about 18 MB per minute, 40 dB); `video_args` in `trial.json` says which.
     Browsers do not all play H.264 4:4:4, so *Watch the videos* plays a 4:2:0 copy that APE
     makes in `work/eval_previews/` (not uploaded; it can be deleted at any time).
   - **`policy_log.h5`** (written by *Upload to the Training machine*, one per run): the inference
     node's log of that policy start without the images. Per published step: the actions, the
     non-image observations, and the debug data (the action chunk the model predicted, raw and
     translated, in the steps in which the model ran; the temporal-ensembling buffer and its
     mask in every step), gzip-compressed, one array per key over all steps. About 1 to 5 MB per
     minute, depending on the chunk length (estimated with rwr_il's ensembling code and made-up
     chunks; not yet made from a real log). The node's own log in `inference_logs/` (about
     1.4 GB per minute, nearly all of it the images) is not sent. Since 2026-11-28 the upload
     **deletes it from this PC** once the run is verified on the Training machine with its
     `policy_log.h5` (same step count as the log); only the network's input images are lost.
     Logs that no evaluated run names (preview starts) are never touched. To keep the logs, run
     `eval_upload.py` by hand with `--keep-inference-logs`. A run whose inference log is gone is
     uploaded without `policy_log.h5`.
   - *Evaluated runs* lists each run with its time, cubes placed, cubes placed in the first 3:00
     (what the course counts; for runs of 3:00 or more) and the seconds per cube.
   - *Open* shows one run: the times of the placements counted, the two videos to check them, −
     and + to correct the count (a + pressed while the videos are open adds a placement at the
     video's time), and a note.
   - **How the count works and how far it is checked.** The detector follows the cube on the
     wooden floor, where it stands out, and counts a placement when the cube reaches the surface
     of its colour and is then back on the floor, sliding away or lying somewhere else than
     before. The rule and its thresholds are in `eval_detect.py`. It was built on the red-cube
     demos of 2026-11-21 and its thresholds were set on them: it finds exactly one placement in
     each of the 66 single-relocation demos (arena poses a0, a1, a2) and 20 to 32 in the five
     3 minute demos, whose true numbers are not known. One of those gave 31 instead of 32 once
     its images had gone through the video compression used here. Counted the way the live
     helper does (the arena is taken from the last 30 s only), the demos give the same numbers
     and times, except one 3 minute demo: 19 instead of 20. In that demo the robot pushed the
     arena about 3 cm aside during the run. Not known: how often a failed attempt of a policy
     is counted by mistake (the demos hold almost no failures), daylight. A cube put on another
     surface is simply not counted.
     **Blue and yellow (2026-11-28).** The first rule missed about a third of them: a blue cube
     is hidden by the arm at the far surface and rolls back slowly, a yellow cube stays in front
     of the hand and its shaded sides were below the old colour threshold. Added: two more ways
     of "reaching the surface" (hidden on the way and out again near it; carried close to it
     while still seen), a slower slide, a wider yellow threshold. Checked on the videos on the
     Robot PC: of the single-relocation demos of s11 to s16, 20 of 20 usable blue ones give one
     placement (one gives 2: the cube lay at the blue edge at the start) and 22 of 22 usable
     yellow ones; 4 demos cannot be used (they end before the release, the cube is barely seen,
     or the file is broken). The 20 red demos of `s01_v1` still give one each. In the policy
     runs of 2026-11-28 the rule finds 9 placements the old one missed (red ones too); each was
     looked at in the video: 8 are placements, one (Hawking `20261128-162932`, 99.4 s) is a cube
     dropped at the edge of the red surface that rolled back, a matter of judgement. Counted the
     live way, the same videos give the same numbers except for a placement in the first
     seconds of some runs (the arena is not known well yet) and the yellow run of Hamilton
     (0 instead of 1). Not handled: a run in which the cube colour is swapped or the arena is
     turned (Heisenberg `20261128-164510`): one colour and, after the run, one arena per run.
   - *Measured automatically* (arm and hand motionless for 5 s or more, number of hand closings,
     arm path) is read from the signals by fixed rules in `eval_trials.py`, for information.
   - A live policy started outside the page (`ros2 topic pub`) is recorded as well, without its
     first moment.
   - Disk: a run's own files are about 80 MB per minute (nearly all video), and the inference
     node still writes its log, about 1.4 GB per minute.
   - Offline test without ROS: `tests/test_eval.py` (needs `fastapi` and `uvicorn`; with
     `APE_TEST_DEMO` it plays a recorded demo through the recorder and the live count).
     Folder layout and upload: `python tests/test_eval_upload.py` (numpy and rsync only; a local
     folder stands in for the Training machine).
     Try the detector on a file: `python eval_detect.py <oakd_front_view.mp4 or processed demo .h5>`.

The top card shows the robot state in words, with the recovery steps when the arm is in
reflex or user-stopped.

## Demo day card (graded runs, since 2026-12-06)

For the graded runs under the rules update of 2026-12-06: each subtask is six 30 s runs, the grade is the median
number of relocations. The TA places the cube, the team starts the policy (about 10 s of preparation), then the TA
starts the 30 s clock. Code: `demo_day.py` (no ROS) and its part of `server.py`; test: `tests/test_demo_day.py`.

**A separate APE.** This version lives on branch `demo-day` in its own checkout, `~/Projects/rwr_system_demo`, and
runs on port 8766: `~/Projects/rwr_system_demo/ape_ui/run_demo.sh` (log in `~/rwr_humble_ws/logs/ape_demo_*.log`),
then http://localhost:8766. Its page header says *Demo day version*. It shares the workspace with the normal APE
(policies, `data/eval`, settings) and uses the ROS code of the main checkout (`~/rwr_humble_ws/src/rwr_system`), so
only APE itself differs. **Run only one APE at a time**: both drive the same station (policy launch, arm mover, NUC
session), and the normal APE's background encoding would run during the demo runs. Port 8766 is also the port
APE's test servers use; while the demo APE runs, start test servers on another port.

- **Demo mode on/off** (button in the card header). While it is on, background encoding and copying wait.
- **Subtask** 2.1 / 2.2 / 2.3, each with its own **policy and checkpoint** (chosen on the day, saved in
  `<workspace>/work/demo_day.json`), for 2.2 also the colour switch's red policy and, optionally, a blue and a yellow one (colours without their own
  policy and unclear pictures run the first policy), and the **start pose**
  (center pose or red drop pose).
- **Controller:** multipanda (default) or the ROS 1 impedance controller (`experiments/ROS1_IMPEDANCE.md`). With the
  impedance controller the NUC side is started by hand (three terminals), then *Start relay* in the card starts
  `ros1_impedance_relay.py`. APE cannot read the robot mode then: a live start and the watchdog only require the relay
  to run and the arm pose to arrive (at most 0.5 s old). A reflex is noticed only when the pose stops; watch Desk.
  The impedance path is used only while demo mode is on.
- **Start launch** starts the policy launch LIVE with the subtask's policy (the colour-switch pair for 2.2). Failed
  checks do not block it.
- **Failed-grasp check** (since 2026-12-07): *Back to the center pose after N failed grasps in a row* under the run
  buttons (off by default, saved with the card's settings, passed on at *Start launch*); see the policy card's
  *Failed-grasp check* above. The arm goes back to the **center pose** also when the subtask's start pose is the red
  drop pose. The Checks table shows whether the running launch has it and whether the motor currents arrive. Only
  this APE is involved: nothing in the main checkout's ROS code changes.
- **Checks** (table on the right): controller, end-effector settings, launch and hand, the policy checks of card 4,
  the station check, the target command (2.3), start pose, live count, disk space. **They never block a run**
  (person's decision 2026-12-06): the team decides on the day what to fix.
- **Run:** *Move to center* / *Move to red drop pose* (the Operate card's moves), then *Start run* (the colour
  switch decides for 2.2), *TA clock started* when the TA starts the clock, *Stop run*. The policy stops by itself
  30 s after the TA mark plus a margin (default 3 s), or after the longest run (default 45 s) if the TA clock was
  not marked. The evaluated run (card 5) gets `demo_day: {subtask, run_number, controller, start_pose}` in its
  `trial.json`, end reason `demo_time` when the card stopped it.
- **Scoreboard:** per subtask, the runs with cube colour, policy, when the TA clock was marked, the live count inside
  the TA's 30 s, the **official** count (typed in from the TA) and a note, and the median (official where entered,
  else live). ✕ takes a run out of the series (kept in the archive), *New series* starts the six runs again.
- **Hand motors** (since 2026-12-06): on while the arm moves to a pose (the hand opens during *Move to center* and
  *Move to red drop pose*) and while a policy runs; off about 3 s after a move has settled and after a run. In demo
  mode there is no 2-minute hold of the open hand before *Start run* (person's decision). The card shows the state.
- **Live count:** the large number next to the timer: placements inside the TA's 30 s of the run going on, or of the
  last run.
- **Layout in demo mode:** only this card, the arm status, *1 · Franka controller* and the Live view are shown (the
  Live view's white floor outline shows where the arena is). *Show hidden cards* brings back every other card
  (Operate, 2, 3, 4, 5) and hides them again. The Target panel (shown for subtask 2.3), *Prediction time* and the
  policy *Log* are moved into this card while the other cards are hidden.

## Franka end-effector settings (red box)

`franka_standard.json` holds the end-effector and load values used for every demo: hand mass 1.33 kg,
centre of mass 2 / −2 / 5 cm, flange-to-end-effector offset 0, no load. Whenever the robot reports other
values, a red box at the top of the page lists them. Do not record or run a policy then: on 2026-11-28
an offset of 10.34 cm, left in Franka Desk, made every policy run of the day worse.

*Set standard values* corrects the end-effector frame, the stiffness frame and the load through the
controller. It only works while no launch runs and the black stop button is pressed, because the
reported hand pose jumps when the frame changes. Afterwards release the button and press *Restart
controller*. Hand mass, centre of mass and inertia can only be changed in Franka Desk (Settings, End
effector); the box says which. The correction does not change Desk, so also set the values there.
Code: `franka_config.py`; test: `tests/test_franka_config.py` (with `MOCK_FRANKA=offset` for the mock station).

To look back: `data/franka_config_log.csv` gets a row whenever the robot's values change (while APE and the
controller run), with the time APE first saw the change and whether it came from Desk (`f_t_ne_cm`) or from the
controller (`ne_t_ee_cm`, `ee_t_k_cm`). Each evaluated run's `trial.json` holds the values at its start and end,
the comparison with the standard, and all parameters of the controller's nodes (`station.controller`);
`trials.csv` has the columns `ee_offset_cm` and `franka_standard`.

## Station check (yellow / red box)

Since 2026-11-30 a *Station check* box under the header lists what differs from the setup the training data
was recorded with (`station_check.py`, reference in `station_standard/`, built from the demos' `.meta.json`,
the processed files and the evaluated runs of 29 Nov). Two kinds of items:

- **Confirm (red box).** The retargeter settings (`retargeter_cfgs_orcahand_v2.yaml`), the retargeter's
  hand-model adjustments (`mano_adjustment_orcahand_v2.yaml`), the hand config and the hand calibration, as
  installed in the workspace, are compared with the texts every demo logged: identical in all demos of
  s02–s20 (the retargeter settings of s01 differed), and the calibration has never changed (s01–s20). If a
  file differs, the box shows the changed lines, and *Start recording*, *Start teleop + recording* and a live
  *Start policy* are refused until someone presses *Confirm the change* (with an optional note). A
  confirmation is for that exact file content (sha256): it is logged in `data/station_check_log.csv`, kept in
  `data/station_check_confirmed.json`, and a further change asks again. Confirmed items stay listed in grey.
  Putting the file back makes the item go away. A file that cannot be read is a warning, not a block.
  *Adopt as new reference* (on a changed or a confirmed item; a note is required) makes the file as it is
  now the reference from then on, e.g. after a recalibration that all later data uses: the item goes away,
  and a later change is shown against the adopted file. Adopted references live on the station, not in the
  repo: `data/station_reference/references.json` holds per file the history (sha256, time, note, the
  reference it replaced) and every adopted text is kept as its own file there, so nothing is overwritten;
  `station_standard/` is never changed. Each adoption is a row in `data/station_check_log.csv` (`action`
  = `adopt`; confirmations have `confirm`), and demos recorded afterwards say in `station_check` which
  reference was in force.
- **Warn (yellow box).** Nothing is refused:
  - *Side camera position* (below).
  - *Camera identity, size and frame rate*: each camera's factory intrinsics (published once a second on
    `/oakd_<cam>/intrinsics`; they differ per device, so they reveal a swapped or replaced camera: front fx
    777.8, cx 472.7, cy 272.5; wrist fx 576.9, cx 469.2, cy 276.2; identical in s01–s20, tolerance 0.5 px),
    the image size (960×540) and the frame rate (median over 30 s below 25 images per second; recorded at 30).
  - *Franka controller parameters*: read from the NUC every 10 minutes while the controller runs and nothing
    is recorded (and at every policy start), compared with the 60 parameters of the 8 controller nodes as read
    at the 29 evaluated runs of 29 Nov (all identical). Text values are kept as hashes only, because
    `robot_description` contains the robot's address. Older demos have no snapshot, so this reference is
    from 29 Nov, not from the demo sessions.
  - *Code with local changes*: uncommitted changes to tracked files of the rwr_system and rwr_il checkouts
    (`handoff/` left out), checked every minute.

Each saved demo's `.meta.json` gets `station_check` (per file: same / differs / confirmed with its time;
cameras; controller differences; code changes; the items shown) and `side_camera`; each evaluated run's
`trial.json` gets the same under `station`.

### Side camera position

Every 3 s APE measures where the robot's base plate, which is bolted to the table, lies in the workspace
image, against the s04 reference (`camera_shift.py`, `camera_ref/`). The arena is moved on purpose, so only
the plate counts; a mask removes the white arena wall (found as a straight line), cables and the base LED.
Two methods must agree within 1 px (SIFT keypoints, ECC alignment), else the frame is skipped (for example
while the arm or a cable covers the plate). The training data was recorded at two camera positions:
26 Nov (s05–s16) dx +0.27, dy +2.12 px, and 28–29 Nov (s17–s20) dx −0.05, dy +7.53 px (every demo within
0.31 and 0.83 px of them). The box warns when the median of the last minute is more than 1.5 px from both
(`camera_ref/ref.json`, `known_positions`, `warn_px`); a camera between the two positions (e.g. dy +5) warns
too. The 29 Nov evening evaluations (1.0–1.3 px from the second position) would not have warned, the
28 Nov 16:27–17:06 runs (dy −34) and s04 itself (2.1 px) would.

Validated on the Training machine on the whole video archive (`~/rwr_task2/logs/station_check`, scripts
`camshift.py`, `validate.py`, `module_check.py`): ECC and SIFT agree within 0.25 px for 95 % of the videos,
the plate's top edge and its screw holes (two more methods, used only there) within 0.2 and 0.9 px, and a
session's demos spread by at most 0.75 px. Measured camera positions (dx, dy in px against s04): 21 Nov
(s01–s03) +0.3 / −3.5 (half the videos measurable); 25 Nov 0 / 0; 26 Nov (s05–s16 and the evaluations)
+0.3 / +2.1; **28 Nov 16:27–17:06 (ten evaluated runs) −2.6 / −34.2**; 28 Nov 18:23 to 29 Nov 00:54
(evaluations, s17–s19) −0.2 / +7.5; s20 −0.7 / +8.1; 29 Nov evening evaluations −1.0 / +7.5. A cube is
about 70 px wide. The room floor on the right of the image was tried as a second landmark and dropped: it
follows the camera less cleanly (it is about 0.75 m further away) and changed with the arena moves of s17.
The check cannot tell a camera turned about its own axis from a shift; it reports the shift at the left
edge of the image.

To see it rather than read numbers: the *Compare with s04* button at the bottom left of the Workspace image
(Live view) opens `static/camera_overlay.html` in a new tab: the live workspace image over an s04 reference
(`static/camera_ref/s04_side_median.png`, per-pixel median of the first frame of the 18 s04 archive videos), as
blend, red (s04) / cyan (live), difference, s04 edges or flicker, with a ×3 zoom on the base plate and the shift
above. Page only (added 2026-12-07); it needs no restart.

Not checked yet: brightness against the *Lighting* label (auto-exposure evens day and night out, so a
useful rule needs its own study).

## Sound cues and header

Since 2026-12-01 the page plays short sounds, because the operator watches the robot, not the screen. They work
everywhere: data collection without a policy, teleop without recording, hand-only teleop and recovery take-overs.

| Sound | When |
|---|---|
| soft tick | a start was pressed (*Start teleop*, *Start teleop + recording*, *Take over*): hold still |
| rising beep | "you can move now": the arm follows the glove. With *Start teleop + recording* it comes after the 1 s finger settle (the fingers follow first), at a take-over after *Finger settle* if that is above 0; never at the press. In a hand-only launch (no arm teleop) it comes when the hand follows |
| falling beep | teleop ends (any pause or stop, after the tail or at once) |
| short beep | Stop pressed: the tail starts |
| double beep | the recording has stopped (the logger) |
| warning tone (four alternating notes) | the policy restarts in 1 s (recovery mode) |

They follow the 10 Hz live stream (`cues` in `/api/live`, `cue_state()` in `server.py`), so they come within about
0.2 s (the tick is played by the page at the press itself); a teleop change must hold for two samples, so a
flicker of the command rate stays silent. Teleop never
counts while a policy drives (its commands look the same) or during a smooth move to a pose. *Sound on / off* in
the header mutes them (remembered in the browser). Browsers only play sound after a click on the page: after
loading it, click once anywhere (switching the sound on plays the rising beep as a check). The header also shows
the free disk space: orange under 50 GB, red under 20 GB.

## Teleop recovery mode (card 4 + Operate card)

Since 2026-11-30 (`recovery.py`): while a policy runs, the operator can take over with the glove, and the
take-over is recorded as a demo, to collect recovery data from the policy's own failures (also provoked ones,
e.g. by moving the cube).

- **Start**: tick *Teleop recovery mode* in card 4, then *Start live*. The recovery demos go to their own
  session, named from card 2's *Session no.* and *Operator* (same numbering rule; press *New* there for a free
  number). The policy launch then also starts the Rokoko ingress, the retargeter (disabled), the arm teleop node
  (paused) and the logger (`run_policy_inference.launch.py recovery_dataset:=<session>`, which includes
  `record_demonstration.launch.py` without its cameras, hand controller and keyboard runner). The inference node
  logs no camera images in this mode (`log_images:=false`; actions, states and timing stay), and *Keep recording
  after Stop* is switched on. A live start needs at least 5 GB of free disk (20 GB until 2026-12-03; a take-over demo is about 0.5 GB raw). *Start preview* with the box ticked
  starts the same launch with the policy in preview and take-over off: to compare *Prediction time* with and
  without the retargeter running on the GPU.
- **Keys** (since 2026-12-03, at the person's request, so the operator with the gloves on needs no mouse; until then
  take-over was the big button only, so that no stray key press could hand the robot to the glove): **Space** does
  what the big button does in this mode except cancelling, so Space takes over while the policy drives and gives
  control back (*Stop*) while you drive; a second press during the tail stops at once. **Esc** cancels the policy
  restart. Space never cancels it. Keys work only while the APE tab has the keyboard focus, not in a text or number
  field, not in preview, and a held key counts once. A refused take-over shows why. Because a stray Space now takes over
  (the fingers go to the glove pose at once), keep the glove near the robot hand's pose while the policy runs.
- **Take over** (Operate card, the big button or Space; only while nothing is pending): checks first (glove
  data, logger idle, robot ready, at least 5 GB free, no unconfirmed station check item); then the policy is
  stopped and its evaluated run ends with `end_reason` `takeover`; APE waits until the policy's arm commands
  have ended (at most 1.5 s), starts the recording, switches the fingers to the glove, waits *Finger settle*
  (card 4, default 0 s) and resumes arm teleop. Arm teleop starts from the arm's measured pose, so the arm does
  not jump; the fingers go to the glove pose at once, so hold the glove roughly like the robot hand. The time
  from the press to the arm following is shown and stored.
- **Abort**: if a step fails (the policy's commands do not stop, the retargeter or the arm teleop refuses), the
  take-over is broken off: the policy stays stopped, teleop is paused (the arm holds its position), a recording
  that had started is dropped, and the page says why in red. Nothing is recorded.
- **Stop**: *Give back* (the big button, or Space) ends the take-over with the tail (keep moving naturally, do not hold still: it is kept as the targets of the last moves, and still end frames are trimmed away). There is no review: the
  demo is saved as it is, labelled `recovery`. The restart countdown (*Restart after* in card 4, default
  3 s, 0 allowed; `recovery.resume_s` in the settings file) starts when the recording stops and runs while the
  demo is saved; the policy starts again when both the save and the countdown are over, and at least 1 s after
  the save, so the warning tone (see *Sound cues*) always comes 1 s before the restart (with 0 s the policy
  starts 1 s after the save). *Cancel restart* in the Operate card (or Esc) stops it, also during the save (the demo is
  still saved). No after-stop move in this mode, and the fingers stay powered.
  A bad demo is removed afterwards with *Discard* in the demo list.
- **Failure label**: from the Stop press on, the Operate card shows large label buttons (missed grasp, dropped
  cube, wrong surface, stuck, cube pushed away, two cubes grasped, collision, other, none) and a *provoked* tick.
  The demo is saved without a label if none is chosen; a label chosen during the tail is saved with the demo, one
  chosen during the save is written as soon as it is saved, and a later click corrects the last saved recovery
  demo (`manifest.csv` and its `.meta.json`), until the next take-over. If the save fails, the label is dropped.
- **What is stored**: only the operator's part, from the take-over to the Stop press plus the tail. The demo's
  `.meta.json` gets `recovery` (policy run/checkpoint, the interrupted evaluated run, failure, settle time,
  timing of the take-over) and `manifest.csv` the columns `source` = `policy_recovery`, `policy`, `eval_run`,
  `failure` and `tail_s` (rwr_il branch `manifest-columns`; `rwr_data.py build --source teleop` leaves recovery
  data out). The interrupted run's `trial.json` gets `recovery_demo` once it is saved; runs started in this mode
  have `recovery_mode` set, so policy comparisons can leave them out.
- Stopping the launch while a recovery demo is recorded or saved is refused (it would be lost); the page offers
  to stop anyway. While the recovery launch runs, *Start teleop* and *Start recording* are refused (take over
  instead), and *Start policy* is refused while the operator has control.

Not yet measured on the robot: how long the logger takes to start (the first frames of a recovery demo), how
long a save takes (estimated 4 s for 15 s), and whether the retargeter slows the policy down (preview).

## Stopping

Stop teleop/recording and the controller with the page's buttons **before** closing the
server (Ctrl-C in its terminal). Ctrl-C also stops whatever the page started. Closing the
browser tab stops nothing.

## Notes

- Things started in a normal terminal are shown as "Running in a terminal"; the page
  cannot stop them and refuses to start a second copy.
- The page only listens on this laptop. `run.sh --host 0.0.0.0` opens it to every device
  on the network, without a password, including the start and stop buttons.
- The NUC password goes from the password box straight into ssh and is never stored. The
  box only accepts it while ssh is asking for it. The *Terminal* fold-out in the NUC card
  is a real terminal on the NUC, for typing a command by hand if a step goes wrong.
- APE never sends arm or hand commands itself. Its buttons call the same ROS services the
  keyboard runner calls (pause/resume, logger, retargeter, hand torque).
- The motion scale switch and the pose moves need the `set_accurate_mode`,
  `set_start_pose_here` and `move2center` services that were added to
  `rwr_system/experiments/run_teleop_rokoko.py`.
- Hand motor current and temperature need the two topics that were added to
  `rwr_system/src/hand_control/hand_control_node.py` (`/right/hand/motor_current`,
  `/right/hand/motor_temperature`). Without them the page shows "not reported".
- Check results are stored in `~/rwr_humble_ws/work/ape_previews/<session>/<demo>/`.
- `tests/mock_station.py` is a fake station for trying APE without the robot. It refuses
  to run on the robot's ROS domain. `tests/mock_inference.py` stands in for the policy launch
  (`APE_INFERENCE_TEST_CMD`); `tests/test_inference.py` covers the policy card and
  `tests/make_policy_config.py` writes a training `config.yaml` for it without training.
  Tests import `server.py`, so a test that calls a NUC endpoint opens a real ssh connection
  to the NUC unless it replaces `nuc.start_controller` first (as `test_inference.py` does).
- *Prediction time* in the policy card (shown while a policy runs, also in preview): the typical and the slowest time of a
  prediction over the last 10 s, and a bar for the oldest camera image or robot reading at the end of the slowest prediction,
  against the inference node's 200 ms limit (dashed line). Green below 150 ms, amber above, red when a step was dropped.
  It needs the `/policy_inference/timing` topic that was added to `rwr_system/experiments/model_inference_node.py`;
  with an older node the meter stays hidden. `summarise_timing` in `server.py` does the arithmetic.
- The policy card reads `APE_POLICY_DIR` (default `~/rwr_humble_ws/policies`). The checks are
  in `policy_checks.py`.
- Data layout (since 2026-11-21): section 2 takes a session number and an operator; the
  page builds the *session* name `s<nn>_<date>_<operator>` from them and today's date, and
  refuses a number that another session already uses. The operator list is the
  `<select id="ses-op">` in `static/index.html`. Recordings go to `~/rwr_humble_ws/data/raw/<session>/`,
  their archives to `data/archive/<session>/`. `data/manifest.csv` has one row per
  demo; dataset versions and the Hugging Face transfer are done by
  `rwr_il/scripts/rwr_data.py` (see `rwr_il/CLAUDE.md`).
- The *Upload to Hugging Face* button was removed on 2026-11-26: the Training machine backs up the archives to
  Hugging Face after each transfer (`hf_backup_archive.py`, below).
- The files as they were before the data layout change are in `backup_before_data_layout/`.
- Live view arm plots: path from above and from the side, measured (blue) and commanded
  (dashed, only while teleop runs), the custom pose as a diamond, plus the readouts *Arm
  behind its command* and *Distance to custom pose*.
- *Lighting* (day, night) is a fourth demo label. At every save APE also writes
  `data/raw/<session>/<demo>.meta.json` with the settings in use: labels, arm motion scale,
  the Franka end-effector and load parameters read from the robot state, the hand config
  and calibration files, both retargeter config files and the `rwr_system` commit.
- The start marker (diamond) and the readout *Distance to the start of this demo* use the
  arm pose at the moment a recording is started from the page; before the first recording
  they use the saved custom pose.
- *Description* is an optional free-text label for the next saved demo only (cleared after
  the save, stored in the `description` column of `manifest.csv`). The *Next demo* line
  under the labels and the *Name in dataset versions* column in section 3 show the file
  name a demo gets in dataset versions (`<session prefix>_<colour>_<number>.h5`), computed
  the same way as in `rwr_data.py`.

## Video archive and transfer

*Transfer new demos* runs `archive_job.py transfer --no-processed` for the session (encoding normally happened in the
background already, demo by demo):

1. **Archive** (`src/logger/encode_archive.py`, niced, 2 recordings at a time; skipped for demos already encoded):
   each raw recording becomes
   `data/archive/<session>/<demo>.<camera>.mp4` (libx264 4:4:4, CRF 12, keyframe every 30 frames) plus
   `<demo>.h5` with every other topic unchanged and the image timestamps, `<demo>.meta.json`, and
   `<demo>.archive.json` (settings, sha256 of each file, PSNR of every frame against the raw image). While it runs,
   `.<demo>.progress.json` holds the frames done (the demo list's progress bar; rsync and the archive tools ignore
   dot files).
   About 6 % of the raw file size (about 2.4 MB per second of recording). `src/logger/reconstruct_raw.py` turns it back into a raw-format file that
   `syncronize_data.py` processes like the original (all non-image data bit for bit; images lossy).
2. **Copy** with `rsync -a --ignore-existing` to the Training machine: `archive/<session>/` under its data root.
   Files that already exist there are never overwritten.
3. **Verify** with `rsync --checksum --dry-run`: a demo is *verified* when all its archive files exist on the
   Training machine with the same content. The same run fetches the Hugging Face
   markers (below) and shows *verified + HF* for demos whose archive is backed up there.
4. **Manifest**: `manifest.csv` is copied to `manifest_inbox/robot_pc.csv` on the Training machine (replaced every
   time). The Training machine's own `manifest.csv` is never overwritten: `rwr_data.py merge-manifest` there adds
   new rows, keeps its own values (e.g. labels corrected there), fills empty fields and lists disagreements in
   `manifest_conflicts.csv`. Except `keep`: there the Robot PC's value wins (since rwr_il `manifest-keep`), so a
   demo discarded at the station is discarded on the Training machine too; an empty value never erases one.
5. **Hugging Face backup** (on the Training machine): `python src/logger/hf_backup_archive.py` uploads
   `archive/<session>/`, `manifest.csv` (the merged one; skipped while `manifest_inbox/` has unmerged changes),
   `datasets/*/version.csv` and `provenance/archive_backup.json` (git commits of rwr_system and rwr_il) to the repo in
   `data/hf_repo.txt`; never `processed/`, `raw/` or dataset files. It then checks the Hub's sha256 of every archive
   file (small files stored in git are downloaded and hashed) and writes `archive/<session>/<demo>.hf.json` for each
   demo whose files all match. It refuses a public repo unless `--allow-public` is given (see *Archive-only transfer*).

Setup, once per station, in the git-ignored `static/local/station.json` (next to `robot_ip`):

```json
{"robot_ip": "...", "archive_host": "<ssh alias of the Training machine>", "archive_data_root": "~/rwr_task2/data",
 "archive_remote_rsync": "~/.local/rsync/rsync", "archive_require_hf_backup": true,
 "archive_after_transfer": ""}
```

- `archive_remote_rsync`: the Training machine has no system rsync; an unpacked rsync 3.2.7 with a wrapper
  lives in `~/.local/rsync/rsync` there (home directory, survives restarts of the instance).
- `archive_transfer_processed`: no longer read (since 2026-11-26 APE always transfers the archive only and makes no
  processed files). *Clear* still deletes processed files left from older sessions together with the rest. The
  Training machine rebuilds the processed files with `src/logger/rebuild_processed.py` (see *Archive-only transfer*).
- `archive_after_transfer` (default empty = off): command started on the Training machine after each verified
  transfer, normally `~/rwr_task2/after_transfer.sh` (see *Archive-only transfer*).
- `archive_require_hf_backup` (default true): *Clear transferred demos* only deletes demos that are verified on
  the Training machine **and** whose archive is on Hugging Face with the same sha256 (`<demo>.hf.json`).

`archive_host` must log in with a key and without any prompt (the job uses ssh `BatchMode`). Both machines
need rsync 3.2.3 or newer (`--mkpath`). ffmpeg with libx264 must be available on the Robot PC (`ffmpeg`
on PATH, `$FFMPEG`, or `pip install imageio-ffmpeg`). Without `archive_host` the job only archives.
The same settings can be given as `$APE_ARCHIVE_HOST`, `$APE_ARCHIVE_DATA_ROOT`, `$APE_REMOTE_RSYNC`,
`$APE_ARCHIVE_TRANSFER_PROCESSED`, `$APE_ARCHIVE_REQUIRE_HF_BACKUP` (0/1), `$APE_ARCHIVE_AFTER_TRANSFER`.
Status files: `work/archive_status/<session>/<demo>.json`. By hand:
`python ape_ui/archive_job.py {transfer,verify,clear} --data data --session <session> --status-dir work/archive_status --host <alias>`.

The Hugging Face upload is unchanged: it uploads what is on disk, so upload before clearing if the raw
recordings should also go to Hugging Face. With archive-only transfer (below) it should not be used any more.

### Archive-only transfer (`archive_transfer_processed: false`)

The Robot PC sends only `archive/<session>/` and `manifest.csv`; the Training machine makes the 10 Hz processed files
itself from the archive:

    python src/logger/rebuild_processed.py [--session S] [--dry-run]    # Training machine, data root ~/rwr_task2/data

For every demo whose archive is complete and verified (`.archive.json` ok, every listed file present with its size
and sha256) and that has no `processed/<session>_10hz/<demo>.h5`, it runs `reconstruct_raw.py` into
`/tmp/rwr_rebuild` (images lzf), then `syncronize_data.py --cfg_file experiments/cfgs/logger/datacollection_right.yaml
--compress` (exactly APE's command, default 10 Hz), adds the root attribute `rebuilt_from_video_archive` (JSON: sha256
of the `.archive.json` and of every archive file, codec settings, logger config sha256, rwr_system commit, time),
copies the file in as `.<demo>.h5.rebuild.part`, checks its sha256 and hard-links it to `<demo>.h5`. The link fails
if the name exists, so an existing processed file (possibly hard-linked by dataset versions) is never replaced; the
new file is read-only. The `/tmp` files are deleted after each demo.

- Idempotent: finished demos are skipped; an interrupted run leaves only `/tmp` files (gone after a restart) and a
  `.rebuild.part`, which the next run removes. One run at a time (lock in `/tmp/rwr_rebuild`).
- Archives still arriving (a listed file missing or short) are skipped quietly and picked up by the next run; a
  file that is complete but has another sha256 is reported as damaged (exit code 1).
- A session whose processed folder already holds files from the Robot PC and still misses demos is skipped as
  *mixed* (the Robot PC is probably still copying processed files; a rebuilt file would make its
  `--ignore-existing` copy skip and its verification fail). `--include-mixed` overrides that.
- Cost: about 15 s for a 9 s demo and 11 min for a 3-minute demo (one CPU core mostly, 6.2 GiB memory at most);
  `--jobs N` rebuilds N demos at a time.
- What differs from the Robot PC's file: only the images (CRF 12 video, about 43 dB PSNR at 960x540, mean error
  about 1 grey level) and the added attribute. Timestamps, poses, hand data, actions, intrinsics and all other
  attributes are bit-identical, and so are dataset versions built from them except for the images (idle trimming
  gives the same frames). Tested 2026-11-25/26 on s02 `20261121_205236` and s03 `20261121_215732`.
- Cuts done on the Training machine (`rwr_il/scripts/cut_episode.py`) change the processed file only; the archive
  keeps the whole recording. The cut is in the manifest's `notes`; a rebuild (only if the processed file were
  deleted) would give the uncut episode.

Manifest: the Robot PC's `manifest.csv` arrives as `manifest_inbox/robot_pc.csv`; `rwr_il/scripts/rwr_data.py
merge-manifest` (rwr_il branch `manifest-merge`, merged into `training-levers`) folds it into the Training machine's
`manifest.csv` (new rows added, empty fields filled, the Training machine's values win, disagreements in
`manifest_conflicts.csv`; except `keep`, where the Robot PC's value wins). Run it before `build` and before the
Hugging Face backup. To discard a demo, use *Discard* in APE: a `keep` changed only on the Training machine is reset
by the next merge while the Robot PC's row still says `keep`.

Order on the Training machine after a transfer: `merge-manifest`, `hf_backup_archive.py`, `rebuild_processed.py`
(the backup first: it takes minutes, the rebuild about 11 min per 3-minute demo, and *Clear* waits for the backup).
All three are safe to re-run. Hugging Face: while the repo is public (team decision of 2026-11-25) the backup needs
`--allow-public`; to go private, make the repo private on the Hub and remove that flag from the wrapper below.

**Automatic start after a transfer.** With `"archive_after_transfer": "~/rwr_task2/after_transfer.sh"` in
`station.json` (empty or missing = off, the default), `archive_job.py transfer` runs that command on the Training
machine over ssh once verification is done (15 s timeout, not waiting for it). If ssh fails, the log gets one line and
the job's exit code is unchanged. On the Training machine, `~/rwr_task2/after_transfer.sh` is a copy of
`src/logger/after_transfer.sh`; its settings at the top hold the checkout path, `--allow-public` and the rebuild jobs.
It detaches itself, then runs the three steps, each under `src/logger/supervise_job.sh` (16 GiB per job, nice 19,
CPU only; killed above 130 GiB unreclaimable or 150 GiB total in the container, so training runs are never the ones
that run out of memory). The rebuild uses `--jobs 2` (a 3-minute demo needs about 6.2 GiB). A failed or killed step
is logged and the next one still runs. A step only starts if the container's unreclaimable memory plus the step's
budget (1 GiB for the merge and for the backup, 16 GiB per rebuild job) stays under 150 GiB. Otherwise it is logged
as "SKIPPED, no memory budget" and retried every 10 minutes until it has run, together with any step the supervisor
did not start or killed because of container memory; steps that already succeeded are not repeated. The merge and
the backup (each under 1 GiB) run with raised supervisor limits (refused or killed above 150 GiB unreclaimable or
above 2 GiB of their own; the container total, mostly file cache, is not limited for them), so training load does
not hold up the Hugging Face backup; the rebuild keeps the default limits (130 GiB unreclaimable / 150 GiB total) and can come hours after the transfer while training fills the container.
Check `latest.log` (or the *HF* state of the demos) before *Clear*. One run at a time
(flock in `/tmp`); a trigger during a run asks for one more full pass. Log:
`~/rwr_task2/logs/after_transfer/<date-time>.log` and `latest.log`. Nothing keeps running after the last step or the
last retry; if the instance restarts mid-run, the next transfer (or running the wrapper by hand) finishes the work. By hand: `~/rwr_task2/after_transfer.sh` (returns at once) or `~/rwr_task2/after_transfer.sh --foreground`.

Since 2026-11-26 APE always transfers the archive only: it encodes each demo in the background, checks the raw file,
and never synchronizes on this PC (`archive_transfer_processed` is no longer read). Keep
`archive_require_hf_backup: true`, so a demo is only deleted once its archive is on the Training machine and on
Hugging Face. Test checklist for the switch: `TEST_VIDEO_ARCHIVE.md`, section 9.

### Live archive (`live_archive: true`, off by default; since 2026-12-03)

Without it a demo is recorded uncompressed (two cameras at 30 fps: about 5.6 GB per minute), saved as a raw `.h5` of
the same size (so a recording needs about 11 GB free per minute until it is saved), and encoded afterwards. With
`"live_archive": true` in `static/local/station.json` (or `APE_LIVE_ARCHIVE=1`), read when a recording or recovery
launch starts, the logger encodes each camera while it records, with the archive's own settings
(`src/logger/live_archive.py`), and writes only the archive: about 80 MB per minute, no raw `.h5`, a save of a few
seconds. The Training machine cannot tell such an archive from one encoded from a raw file (same layout, timestamps
and quality; `tests/offline/test_live_archive.py`); its `.archive.json` has `"live": true` and no `source_bytes`.

- The logger writes the archive with `<demo>.archive.pending.json`. APE copies the demo's `.meta.json` in right after
  the save and writes `<demo>.archive.json` (then the background copies it as usual). A live archive recorded
  without APE is completed by the background or `archive_job.py` after 2 minutes, without `.meta.json`.
- Registering needs an rwr_il whose `rwr_data.py scan` knows live archives (branch `live-archive`, 2026-12-03).
- There are no raw frames: the check after the save decodes each video completely (frame count) but compares only
  24 frames per camera with the originals. *Check* (raw inspection) does not run for these demos; *View* plays the
  archive.
- An encoder that falls behind drops frames instead of slowing the recording (`frames_dropped` in `.archive.json`,
  a warning in the logger's log). Measured on the Robot PC: the archive settings need about 4 CPU cores for both
  cameras live (4x faster than real time).
- *Clear* has nothing to delete for these demos (the archive stays on this PC, as for every cleared demo).

