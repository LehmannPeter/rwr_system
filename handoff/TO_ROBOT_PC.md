# Instructions for the Robot PC

Written on the Mac or the Training machine (append only; `git pull --rebase` first and take the next free ID). The session on the Robot PC carries out every instruction whose ID is not yet listed in `ROBOT_PC_STATE.md`, and records the result there. Rules: `handoff/README.md`.

Template:

```
## <date>-<nn>: <title>
Why: <one line>
Steps: <numbered, exact commands where possible>
Report back: <what to write into ROBOT_PC_STATE.md>
```

---

## 2026-11-21-01: Identify this machine and report its setup
Why: the Mac session knows nothing about the Robot PC yet.
Steps:
1. Write `robot_pc` into `.machine` at the root of this repo and of the `rwr_il` checkout.
2. Fill every row of the "Setup" table in `ROBOT_PC_STATE.md`. For the GPU give the `nvidia-smi` model and memory, or "none".
Report back: the filled table.

## 2026-11-23-01: Cut the failed last 10 s off the first session 03 episode
Why: in `s03_2026-11-21_Clarence/20261121_215255.h5` the arm stops following the glove about 9 s before the end (the command runs up to 77 cm away from the arm while the arm holds the cube in the air). The person asked to remove that part from the raw and the processed file. The Mac has no raw file and only a read token for Hugging Face, so it has to happen here.
Steps:
1. Get the tool without changing the branch of the `rwr_il` checkout: `cd <rwr_il checkout> && git fetch origin && git worktree add ~/rwr_il_training_levers origin/training-levers` (if the folder exists already: `git -C ~/rwr_il_training_levers checkout --detach origin/training-levers`).
2. Dry run, in the pixi environment (needs `h5py`, `numpy`): `python3 ~/rwr_il_training_levers/scripts/cut_episode.py s03_2026-11-21_Clarence 20261121_215255.h5 --end-frame 1447`. It must print "remove 100 frames (10.0 s)" and the cut-off time stamp `1795294309933333109`. If either differs, stop and report; do not apply.
3. Check the free disk space: the rewrite needs room for a second copy of the raw file. Then ask the person at the station for their go-ahead and run the same command with `--apply`. The originals stay next to the new files as `*.h5.uncut`.
4. Upload the cut processed file in place of the old one: `pixi run hf upload PeterLehmann/rwr-task2 ~/rwr_humble_ws/data/processed/s03_2026-11-21_Clarence_10hz/20261121_215255.h5 processed/s03_2026-11-21_Clarence_10hz/20261121_215255.h5 --repo-type dataset`, then `rwr_data.py push --no-raw` for the manifest note. (The raw files of session 03 are not on Hugging Face; leave that as it is unless the person says otherwise.)
5. Do not delete the `.uncut` files. Tell the person they are there and how large they are; deleting them is their decision.
Report back: the output of step 2 and step 3 (frames kept and removed per raw topic), the sizes before and after, whether the upload succeeded, and where the `.uncut` files are.

## 2026-11-25-01: Video archive: set up the transfer, archive s01–s03 if their raw files still exist, run the test checklist
Why: the video archive code (branch `video-archive`; `policy-eval` contains the same code) adds to APE's "Process and check new demos" an MP4 archive of every raw recording (about 6 % of its size), a checksum-verified copy to the Training machine and a guarded "Clear transferred demos". Most raw recordings of s01–s03 never reached Hugging Face, so if they are still on this PC they are the only copy.
When: only **after** the team has finished testing the `policy-eval` branch (both repos) and has set up ssh to the Training machine. Do not start while that test is still going on.
Where this instruction lives: on `main`. If this checkout is on another branch (e.g. `policy-eval`), read the current version with `git show origin/main:handoff/TO_ROBOT_PC.md` instead of the file in the checkout, and commit the report on `main` through a worktree as described at the end.
Steps:
1. Ask the person at the station before you start: steps 6–7 run APE jobs that keep the CPU busy (do not run them during recording or a policy run), and the checklist in step 7 contains deletion tests. No step moves the robot or the hand.
2. Stay on the current branch (no switch); check that it is clean and has the archive code:
   ```bash
   cd ~/Projects/rwr_system && git branch --show-current && git log -1 --oneline    # expected: policy-eval; write both down for the report
   git status --short    # must be empty; otherwise stop and report (blocked), do not stash or discard anything
   git fetch origin
   for f in ape_ui/archive_job.py src/logger/encode_archive.py; do
     if [ -f "$f" ] && git diff --quiet origin/video-archive -- "$f"; then echo "$f: same as video-archive"; else echo "$f: MISSING or DIFFERENT"; fi
   done
   ```
   Both lines must say "same as video-archive". If either says MISSING or DIFFERENT, the checkout is on a branch without the archive code (or with another version of it): stop and report (blocked); do not switch branches. `rwr_il` stays on its current branch: the archive does not use it.
3. ssh to the Training machine, host alias `rwr-instance`:
   - If `ssh -o BatchMode=yes rwr-instance true` already returns at once without any prompt and `ssh -G rwr-instance | grep -i identityfile` shows `~/.ssh/rwr_collect` (the team set it up before the policy-eval test), skip the setup below and only do the version checks in the last bullet.
   - Copy the gateway key from the team zip into `~/.ssh/` (`chmod 600`). Gateway host, user and port are in the zip; never copy them into this repo.
   - Make a new passwordless key for the transfers: `ssh-keygen -t ed25519 -N "" -f ~/.ssh/rwr_collect -C "robot-pc rwr_collect"`.
   - Send `~/.ssh/rwr_collect.pub` (the public key only, never the private one) to Johan or David in the team chat; either of them adds it to `~/.ssh/authorized_keys` of the account on the Training machine. Wait for their confirmation.
   - Add to `~/.ssh/config`, with the values from the team zip in place of the `<…>`:
     ```
     Host rwr-gateway
         HostName <gateway host>
         User <gateway user>
         IdentityFile ~/.ssh/<gateway key file>
         IdentitiesOnly yes
     Host rwr-instance
         HostName <instance host>
         User <user of that account on the instance>
         ProxyJump rwr-gateway
         IdentityFile ~/.ssh/rwr_collect
         IdentitiesOnly yes
     ```
   - Check: `ssh -o BatchMode=yes rwr-instance true` returns at once without any prompt, and `ssh rwr-instance '~/.local/rsync/rsync --version'` prints rsync 3.2.7. Also `rsync --version` on this PC is 3.2.3 or newer.
4. In `ape_ui/static/local/station.json` (git-ignored; keep `robot_ip`), add `"archive_host": "rwr-instance"`, `"archive_remote_rsync": "~/.local/rsync/rsync"` and, **for now**, `"archive_require_hf_backup": false`. Leave `archive_data_root` and `archive_transfer_processed` unset (defaults: `~/rwr_task2/data`, true). Restart APE after editing the file.
   - `archive_require_hf_backup: false` is temporary: the Hugging Face backup of the archive is not set up yet, and without it no *Clear* in the checklist could pass. While it is false, *Clear transferred demos* deletes this PC's copies as soon as they match on the Training machine, so a cleared demo then exists **only on the Training machine** (archive + processed), plus the processed copies already on Hugging Face (sessions s00–s03 only; nothing of new sessions). Remove the key again (default true) as soon as the backup runs there.
   - Check ffmpeg: `ffmpeg -hide_banner -encoders | grep libx264` (else `pixi run pip install imageio-ffmpeg`).
5. Check whether the raw files of s01–s03 still exist, in the data folder APE uses (APE takes `$RWR_WS/data`, default `~/rwr_humble_ws/data`; read it from the running APE rather than assuming it):
   ```bash
   DATA=$(curl -s localhost:8765/api/datasets | python3 -c "import json, sys, pathlib; d = json.load(sys.stdin)['datasets']; print(pathlib.Path(d[0]['processed_dir']).parent.parent if d else '')")
   echo "APE data root: $DATA"    # empty: APE is not running or lists no session; stop and report (blocked)
   cd "$DATA" && for s in raw/s01_* raw/s02_* raw/s03_*; do echo "$s: $(ls $s/*.h5 2>/dev/null | wc -l) h5, $(du -sh $s 2>/dev/null | cut -f1)"; done
   df -h "$DATA"
   ```
   Expected counts if complete: s01 20, s02 46, s03 5. Report the data root in `ROBOT_PC_STATE.md` if it is not `~/rwr_humble_ws/data`.
6. If any of them exist: archive them before anything else. In APE choose each of these sessions and press *Process and check new demos* (one at a time). This only reads the raw files and copies to the Training machine; it deletes nothing. Expected: every demo becomes *verified* (not *+ HF* yet). Exception: `s03 … 20261121_215255` may stay *not verified*: its files were cut separately on the Training machine and here (instruction 2026-11-23-01), so the two copies can differ byte for byte. That is correct, and it must not be cleared. If this PC's processed files of a session were deleted earlier, the job re-creates them, and they may differ byte for byte from the copies already on the Training machine. Those demos then show *not verified* ("processed … different"): report the counts and change nothing on either machine. Do **not** press *Clear transferred demos* for s01–s03. The `*.h5.uncut` originals left by instruction 2026-11-23-01 are not archived and not copied; leave them where they are.
7. Then follow `ape_ui/TEST_VIDEO_ARCHIVE.md` from section 0 (skip its first item, `git switch video-archive`: stay on the branch from step 2), using a new short test session with 2–3 demos, with two changes because `archive_require_hf_backup` is false: skip section 3 (Hugging Face requirement), and in section 4 start from all demos *verified* (not *verified + HF*). Get the person's OK before each step that deletes something (the *Clear* steps in section 4, and the remote byte change there, which Johan or David makes on the Training machine).
Report back in `ROBOT_PC_STATE.md` **on `main`**: this checkout is not on `main` (it stays on the branch from step 2), so edit and commit the report in a worktree of `main` (`git worktree add ~/rwr_system_main main`, then the usual commit of only that file and `git pull --rebase && git push` there):
- the branch and commit from step 2, and the two lines of its archive-code check;
- ssh: working yes/no, rsync versions on both sides (no host names, users or keys);
- the APE data root from step 5;
- s01–s03: number of raw h5 files and GB per session, and for each session the counts *archived / verified / not verified* with the reasons shown in APE;
- archive size vs raw size, and encoding time per demo;
- each checklist item: passed / failed (with the log line);
- anything that was blocked, and why.

## 2026-11-26-01: Evaluated runs: new folder layout, archive video settings, upload button
Why: evaluated policy runs are now kept in `data/eval/<policy run>/<checkpoint>/<run id>/` (e.g. `Ampere_20261121-180315_s01_v1_act/best_model/20261125-114115/`), their videos are encoded with the demo archive's settings (H.264 4:4:4, CRF 12, still 10 frames per second), and card 5 has a button *Upload to the Training machine*. The upload also sends `policy_log.h5` per run: the inference node's log of that run without the images (published actions, predicted chunks, temporal-ensembling buffer, about 1–5 MB per minute instead of about 1.4 GB). Code: commit `5a18b19`, merged into `main` as `996f076`; tests ran on the Training machine only. The Training machine's copy of the 20 runs of 2026-11-25 has already been moved into the new layout (checksums of all 60 videos and signals files unchanged).
Steps:
1. Ask the person at the station before step 3: it restarts APE, and a restart stops every launch APE started. No policy may be running, and no demo may be being recorded or saved.
2. In the `rwr_system` checkout APE runs from (on `policy-eval`): `git status --short`. If it lists changes to tracked files under `ape_ui/`, `src/logger/`, `experiments/` or `CLAUDE.md`, stop and report them (blocked); do not commit, stash or discard them. Otherwise: `git fetch origin && git merge --ff-only origin/main`. That checkout then has the same code as `main`. If the fast-forward is refused, stop and report the message (blocked).
3. Restart APE (`ape_ui/run.sh`). In its terminal output, expect "Evaluated runs: 20 moved into the folders of their policy and checkpoint." (or the number of runs that were in `data/eval/`), with no line listing a problem below it. Then check: `find ~/rwr_humble_ws/data/eval -maxdepth 1` shows only policy folders and `trials.csv`, and card 5 lists all runs as before, with an *Uploaded* column and the button *Upload to the Training machine* above the list.
4. Open one old run in card 5 and press *Watch the videos*: both videos must play. Then press *Upload to the Training machine*. The log in card 3 should:
   - send no video or `signals.h5` of the 20 runs again (they are on the Training machine with the same content);
   - write a `policy_log.h5` for every run whose inference log is still in `~/rwr_humble_ws/inference_logs/`;
   - end with "Verified on the Training machine: N of N run(s)".
   The *Uploaded* column then shows *yes* for every run. Do not delete anything in `inference_logs/`; whether to delete the logs is the person's decision.
5. Only if the person wants a live test now, with two people present and one at the stop button (this instruction does not authorise motion): one short live policy run (about 1 minute) with any checkpoint. During it, note the CPU load of the two `ffmpeg` processes (`top`, sorted by CPU) and whether *Prediction time* in card 4 changes compared with earlier runs. After it, in that run's `trial.json`: `video_frames_lost` (should be 0) and `video.oakd_front_view.video_args` (should contain `yuv444p`). Watch its videos in card 5, then upload it. If frames were lost or the policy paused more than before, restart APE with `APE_EVAL_VIDEO_PRESET=veryfast` in the environment (about a third of the CPU time, about 1 dB lower quality) and repeat the run once.
Report back in `ROBOT_PC_STATE.md`:
- the commit of the code checkout after step 2;
- the move line from APE's output (step 3), and any problem lines;
- whether both videos played (step 4);
- from the upload log (step 4): runs verified, `policy_log.h5` files written, runs without an inference log, and the size of one `policy_log.h5` next to the size of its inference log;
- if step 5 was done: the ffmpeg CPU load, prediction time before and during, `video_frames_lost`, MB per minute of the two videos, and whether `veryfast` was needed;
- anything blocked, and why.

## 2026-11-26-02: Archive-only transfer: check the setting, turn on the after-transfer step
Why: the team switched to archive-only transfer on 2026-11-25. The Training machine rebuilds the 10 Hz processed files from the video archive (`src/logger/rebuild_processed.py`; tested there: everything except the images is bit-identical to this PC's processed files), backs the archive up to Hugging Face and merges `manifest.csv`. With the new setting `archive_after_transfer`, *Process and check new demos* starts that work on the Training machine right after each verified transfer, so nobody has to run it by hand. Code: commit `5bb3d87` on `main`. Without the new setting nothing changes.
Steps:
1. Do this between two sessions, after 2026-11-26-01. Ask the person at the station before step 3: it restarts APE, and a restart stops every launch APE started. No policy may be running, no demo may be being recorded or saved, and no *Process* or *Clear* job may be running.
2. In the `rwr_system` checkout APE runs from: `git status --short`. If it lists changes to tracked files under `ape_ui/`, `src/logger/`, `experiments/` or `CLAUDE.md`, stop and report them (blocked); do not commit, stash or discard them. Otherwise: `git fetch origin && git merge --ff-only origin/main`, then `git log -1 --oneline` must show `5bb3d87` or a later commit. If the fast-forward is refused, stop and report the message (blocked).
3. In `ape_ui/static/local/station.json` (git-ignored, do not commit; keep every other key):
   - `archive_transfer_processed` must be `false`. Note its value before you change anything; set it to `false` if it is missing or `true`.
   - add `"archive_after_transfer": "~/rwr_task2/after_transfer.sh"`.
   - leave `archive_require_hf_backup` as it is (2026-11-26-03 turns it on).
   Restart APE (`ape_ui/run.sh`).
4. Follow section 7 of `ape_ui/TEST_VIDEO_ARCHIVE.md`, skipping its first two items (the code is already on this checkout and the setting is set). Use a new short test session with 2–3 demos, and get the person's OK before its *Clear* item. The log of *Process and check new demos* must show only the `archive/` rsync (no `processed/` rsync), "Verified on the Training machine: N of N demo(s)", and then "After-transfer step started on the Training machine". The Training machine's `~/rwr_task2/logs/after_transfer/latest.log` is checked there (ask David or Johan, or check it over ssh: `ssh <archive_host> 'tail -30 ~/rwr_task2/logs/after_transfer/latest.log'`). It must show merge-manifest and hf-backup "ok"; rebuild is either "ok" or "SKIPPED, no memory budget … retried" (it waits while training runs fill the Training machine, and is retried every 10 minutes), and then "after_transfer done" or "still to run: rebuild".
5. Do not use *Upload to Hugging Face* (`rwr_data.py push`) for new sessions any more: it uploads raw and processed files, and its `manifest.csv` would replace the merged one on the Hub. The Training machine backs up the archive.
Report back in `ROBOT_PC_STATE.md`:
- the commit of the code checkout after step 2;
- the value `archive_transfer_processed` had before step 3, and the keys you changed (not the file);
- the result of each section 7 item, and the last line of the job log ("After-transfer step started …" or "… not started …" with its reason);
- anything blocked, and why.

## 2026-11-26-03: Clear only demos that are backed up on Hugging Face
Why: `archive_require_hf_backup` has been `false` since 2026-11-25 because the archive was not backed up yet. Since 2026-11-25 16:37 the Training machine backs up every archive to Hugging Face and writes a marker per demo after checking the Hub's sha256 (92 of 92 demos as of 2026-11-26). With the setting back on, *Clear transferred demos* deletes a demo here only when it is verified on the Training machine **and** backed up on Hugging Face.
Steps:
1. After 2026-11-26-02 passed. Ask the person at the station before the restart in step 2 (same conditions as in 2026-11-26-02, step 1).
2. In `ape_ui/static/local/station.json` set `"archive_require_hf_backup": true` (or remove the key; true is the default). Restart APE.
3. Follow section 8 of `ape_ui/TEST_VIDEO_ARCHIVE.md`. Get the person's OK before each *Clear*.
4. From now on a demo that shows *verified* but not *verified + HF* stays on this PC; that is expected for a few minutes after each transfer, until the after-transfer step on the Training machine has backed it up.
Report back in `ROBOT_PC_STATE.md`:
- the result of each section 8 item;
- per session still on this PC: how many demos show *verified + HF*;
- anything blocked, and why.

## 2026-11-26-04: Test APE on branch `ape-background`: background encoding, *Transfer new demos*, View from the raw file
Done by hand at the station on 2026-11-26 (section 9); nothing more to do for this instruction.
Why: so that a session is ready to transfer the moment it ends. On branch `ape-background`, APE encodes each demo into its video archive in the background as soon as it is saved (suspended while a demo is recorded, reviewed or saved), checks the raw file afterwards, and no longer processes anything on this PC. *Process and check new demos* becomes *Transfer new demos*, *Upload to Hugging Face* is gone, each demo shows its progress, *View* plays the raw file right after the save, and *Clear* keeps the video archive (about 2 MB per second of recording: 15 MB for a short demo, 350 MB for a 3-minute run) so cleared demos can still be viewed. Tested on the Training machine without ROS (51 of 51 checks); not yet run here or in a browser. The branch is merged into `main` only after this test passes.
Steps:
1. Between two sessions, after 2026-11-26-02 passed. Ask the person at the station before step 2: it restarts APE, and a restart stops every launch APE started. No policy may be running, no demo may be being recorded or saved, and no *Process*, *Clear* or evaluation upload job may be running.
2. In the `rwr_system` checkout APE runs from: `git status --short`. If it lists changes to tracked files under `ape_ui/`, `src/logger/`, `experiments/` or `CLAUDE.md`, stop and report them (blocked); do not commit, stash or discard them. Otherwise: note the branch and commit (`git status -sb`, `git log -1 --oneline`), then `git fetch origin && git switch ape-background` (it creates the local branch from `origin/ape-background`). `git status -sb` must show `## ape-background...origin/ape-background` and `ls ape_ui/background.py` must find the file; if not, `git switch main` and stop (blocked). Restart APE (`ape_ui/run.sh`, with its full path).
3. Follow section 9 of `ape_ui/TEST_VIDEO_ARCHIVE.md` with a new test session (e.g. `s92_<date>_test`). Recording the test demos moves the robot: only with the usual two people, one at the stop button. The stream-gap item restarts APE twice (once with `APE_ENCODE_WHILE_RECORDING=1`, once without): ask the person before each restart, and make sure APE runs without the variable at the end.
4. Get the person's OK before *Clear transferred demos*. Clear only the test session.
5. If any item of section 9 fails, or APE does not start or behaves wrongly on this branch: stop testing, ask the person, then go back to `main`: `git switch main && git merge --ff-only origin/main`, restart APE, and check that card 3 shows *Process and check new demos* again. Leave the test session's files as they are (do not clear them on `main` without the person's OK).
6. If every item passed: stay on `ape-background` for now. Switching back to `main` after the merge comes in a later instruction.
Report back in `ROBOT_PC_STATE.md`:
- the branch and commit before step 2, and the commit of `ape-background` used;
- the result of each section 9 item, including the encode time per demo and the table of largest stream gaps (first group: encoding held during recording; second group: encoding running);
- whether the live view, the stream rates or the arm stalled during any recording;
- if step 5 was needed: which item failed, what happened, and that APE runs on `main` again;
- anything blocked, and why.

## 2026-11-26-05: Test APE on branch `ape-discard`: each demo copied when encoded, *Discard* next to *View*
Why: so that a session needs no transfer at its end, and a bad demo can be dropped from the list. Branch `ape-discard` contains `ape-background` (2026-11-26-04) and adds: each demo is copied to the Training machine and verified as soon as it is encoded (only that demo's files, about 350 MB for a 3-minute demo, suspended during recordings like the encode; off with `"archive_copy_each_demo": false` in `station.json`); a *Discard* button per demo (sets `keep` to `discard` in `manifest.csv`, *Undo* sets it back): a discarded demo is not encoded, copied or checked, and *Clear* deletes its raw file even if it was never copied; one that is already on the Training machine stays there, and the merge there now takes this PC's `keep` value, so it is left out of dataset versions. Precondition, on the Training machine, in place before this instruction was pushed: the merge takes this PC's `keep` value (rwr_il branch `manifest-keep`). Section 9 (2026-11-26-04) was done by hand on `ape-background` on 2026-11-26, so only section 10 is tested here. Tested on the Training machine without ROS (39 of 39 checks, and section 9's test 51 of 51 on this branch); not yet run here or in a browser. Merged into `main` only after this test passes.
Steps:
1. Between two sessions, after 2026-11-26-02 passed. Ask the person at the station before step 2: it restarts APE, and a restart stops every launch APE started. No policy may be running, no demo may be being recorded or saved, and no *Transfer*, *Clear* or evaluation upload job may be running.
2. In the `rwr_system` checkout APE runs from: `git status --short`. If it lists changes to tracked files under `ape_ui/`, `src/logger/`, `experiments/` or `CLAUDE.md`, stop and report them (blocked); do not commit, stash or discard them. Otherwise: note the branch and commit, then `git fetch origin && git switch ape-discard`. `git status -sb` must show `## ape-discard...origin/ape-discard` and `grep -c copy_command ape_ui/station_data.py` must print a number above 0; if not, switch back to the branch noted and stop (blocked). Restart APE (`ape_ui/run.sh`, with its full path).
3. Follow section 10 of `ape_ui/TEST_VIDEO_ARCHIVE.md` with a new test session (e.g. `s93_<date>_test`). Recording the test demos moves the robot: only with the usual two people, one at the stop button.
4. Get the person's OK before every *Clear transferred demos*, and clear only the test session. On this branch *Clear* also deletes the raw files of discarded demos that were never copied: those are then gone for good.
5. If an item of section 10 fails, or APE does not start or behaves wrongly on this branch: stop testing, ask the person, then go back to `ape-background`: `git switch ape-background`, restart APE, and check that card 3 has no *Discard* button. Leave the test session's files as they are.
6. If every item passed: stay on `ape-discard`. Switching back to `main` after the merge comes in a later instruction.
Report back in `ROBOT_PC_STATE.md`:
- the branch and commit before step 2, and the commit of `ape-discard` used;
- the result of each section 10 item, including the copy time per demo;
- whether the live view, the stream rates or the arm stalled during any recording;
- if step 5 was needed: which item failed, what happened, and which branch APE runs on now;
- anything blocked, and why.

## 2026-11-28-01: Arena pose *mixed* in card 3 (update `ape-discard`)
Why: for continuous recordings during which the arena is moved between poses or pushed (disturbances), the label choice needs a value that covers the whole recording. Commit `a50c4d9` on `ape-discard` adds *mixed* to the *Arena pose* dropdown (after a0, a1, a2); a demo saved with it gets `arena_pose=mixed` in `manifest.csv` and in its `.meta.json`. Only `ape_ui/static/index.html` changed (one line); nothing on the Training machine needs changing.
Steps:
1. Between two sessions. Ask the person at the station before step 3: it restarts APE, and a restart stops every launch APE started. No policy may be running, no demo may be being recorded or saved, and no *Transfer*, *Clear* or evaluation upload job may be running.
2. In the `rwr_system` checkout APE runs from: `git status --short`. If it lists changes to tracked files under `ape_ui/`, `src/logger/`, `experiments/` or `CLAUDE.md`, stop and report them (blocked); do not commit, stash or discard them. `git status -sb` must show branch `ape-discard`; if it shows another branch, stop and report it (blocked). Otherwise: `git fetch origin && git merge --ff-only origin/ape-discard`, then `git log -1 --oneline` must show `a50c4d9` or a later commit. If the fast-forward is refused, stop and report the message (blocked).
3. Restart APE (`ape_ui/run.sh`, with its full path). Reload the page in the browser (Ctrl+Shift+R) and check that card 3's *Arena pose* dropdown lists *mixed*. No recording is needed for this check.
4. Tell the person: use *mixed* for a recording during which the arena is moved between poses or disturbed. A dataset built with `--arena a0` (or a1, a2) leaves these demos out; build without `--arena`, or add `mixed` to the list, to train on them.
Report back in `ROBOT_PC_STATE.md`:
- the commit of the code checkout after step 2;
- whether the dropdown shows *mixed*;
- anything blocked, and why.

## 2026-11-28-02: Run APE from `main` again
Why: `ape-discard` (with the arena pose *mixed* of 2026-11-28-01) was merged into `main` on 2026-11-28 (`a198635`); its code is identical to `ape-discard` `a50c4d9`. From now on APE runs from `main`, and later fixes come as `git merge --ff-only origin/main`. If 2026-11-28-01 is not done yet, this instruction covers it: report both IDs.
Steps:
1. Between two sessions. Ask the person at the station before step 4: it restarts APE, and a restart stops every launch APE started. No policy may be running, no demo may be being recorded or saved, and no *Transfer*, *Clear* or evaluation upload job may be running.
2. Free the branch name `main`: it is checked out in the reports worktree `~/rwr_system_main`, and git does not let two worktrees use the same branch. In `~/rwr_system_main`: `git status --short` must print nothing (otherwise stop and report it, blocked). Then `git fetch origin && git switch -c robot-pc-state --track origin/main`. From now on, publish reports from there with `git add handoff/ROBOT_PC_STATE.md && git commit -m "..." && git pull --rebase && git push origin HEAD:main` (a plain `git push` is refused, because the branch name differs from `main`).
3. In the `rwr_system` checkout APE runs from (`~/Projects/rwr_system`): `git status --short`. If it lists changes to tracked files under `ape_ui/`, `src/logger/`, `experiments/` or `CLAUDE.md`, stop and report them (blocked); do not commit, stash or discard them. Note the branch and commit (`git status -sb`, `git log -1 --oneline`). Then `git switch main && git merge --ff-only origin/main`. `git status -sb` must show `## main...origin/main`, `git log -1 --oneline` must show `a198635` or a later commit, and `grep -c copy_command ape_ui/station_data.py` must print a number above 0. If any of these fails: `git switch ape-discard`, restart APE, and stop (blocked).
4. Restart APE (`ape_ui/run.sh`, with its full path). `station.json` is git-ignored and stays as it is. Reload the page (Ctrl+Shift+R) and check: card 3 shows *Transfer new demos* and a *Discard* button per demo, and the *Arena pose* dropdown lists *mixed*. No recording is needed.
5. If APE does not start or behaves differently from before: `git switch ape-discard`, restart APE, and report what happened.
Report back in `ROBOT_PC_STATE.md`:
- the branch and commit before step 3, and the commit after it;
- the result of the checks in step 4;
- in the Setup table: APE's checkout is on `main`, and reports are committed from `~/rwr_system_main` on branch `robot-pc-state` with `git push origin HEAD:main`;
- 2026-11-26-05 can be listed as done (merged into `main`), unless the team saw a problem with it;
- anything blocked, and why.

## 2026-11-28-03: Test the target-colour command for the bonus subtask (branch `task-command`)
Why: for subtask 2.3 (several cubes, target colour given as a command) branch `task-command` (`abe4181`, = `main` `9141908` plus one commit) adds a *Target command* panel to APE's Operate card, **off by default**. Off: nothing changes. On: APE publishes the target (`red`, `blue` or `yellow`) on `/task_description` 5 times per second, the logger records it, each saved demo's `.meta.json` gets the list of target changes (`task_command`), and the synchronisation turns it into `observations/task_onehot` (one-hot per frame). The inference node gives it to policies trained with rwr_il `task_command.enabled=true` and pauses them while no command arrives; for all other policies it behaves as before. Details: `ape_ui/README.md`, Operate card, *Target command*. Tested on the Training machine without ROS only (parser and synchronisation 14 tests, APE 9 tests with a stand-in for the ROS node, `test_eval` unchanged, training and checkpoint loading on synthetic data); never run with ROS. No policy trained with the command exists yet, so this test covers APE and the recording, plus a preview check that existing policies still run. Nothing in rwr_il has to change on this PC.
Steps:
1. Between two sessions. Ask the person at the station before step 3: it restarts APE, and a restart stops every launch APE started. No policy may be running, no demo may be being recorded or saved, and no *Transfer*, *Clear* or evaluation upload job may be running.
2. In `~/Projects/rwr_system`: `git status --short`. If it lists changes to tracked files under `ape_ui/`, `src/`, `experiments/` or `CLAUDE.md`, stop and report them (blocked); do not commit, stash or discard them. Note the branch and commit (`git status -sb`, `git log -1 --oneline`). Then `git fetch origin && git switch task-command`. `git status -sb` must show `## task-command...origin/task-command` and `ls ape_ui/target.py src/common/task_command.py` must find both files; if not, `git switch main` and stop (blocked).
3. Environment checks, in the pixi environment of `~/rwr_humble_ws`:
   - `pixi run python -c "from faive_system.src.common.task_command import parse_colour; print(parse_colour('Pick the BLUE cube'))"` must print `blue`.
   - `readlink -f ~/rwr_humble_ws/install/experiments/share/experiments/cfgs/logger/datacollection_right.yaml` must point into `~/Projects/rwr_system/`. If it is a plain file instead, run `colcon build --symlink-install --packages-select experiments logger` and check again.
   - `grep -c task_description ~/rwr_humble_ws/install/experiments/share/experiments/cfgs/logger/datacollection_right.yaml` must print 3.
   If one fails: `git switch main`, restart APE, stop (blocked).
4. Restart APE (`~/Projects/rwr_system/ape_ui/run.sh`, with its full path) and reload the page (Ctrl+Shift+R). Check: the Operate card has *Target command (bonus 2.3)* above *Demo labels*, set to *Off*; `curl -s localhost:8765/api/status | python3 -c "import json,sys; print('target' in json.load(sys.stdin)['features'])"` prints `True`.
5. Start the station launch and a new test session (e.g. `s94_<date>_test`). The following recordings move the robot: only with the usual two people, one at the stop button. Keep every test demo short (10–40 s).
   a. Panel **off**: record one demo of about 10 s and save it. In another terminal with the station's ROS environment (`ROS_DOMAIN_ID=7`, `RMW_IMPLEMENTATION=rmw_cyclonedds_cpp`, `CYCLONEDDS_URI=file://$HOME/Projects/rwr_system/ape_ui/cyclonedds.xml`): `ros2 topic info /task_description` shows no publisher from APE.
   b. Switch the panel **on**, mode *Manual*. The field says "no target: choose a colour"; *Start teleop + recording* must be refused with a message about the missing target.
   c. Press key 2 (or the *blue* button): the field turns blue. `ros2 topic hz /task_description` shows about 5 Hz, `ros2 topic echo --once /task_description` shows `data: blue`. The *Off* button must be refused while recording (try it during d).
   d. Record a demo of about 30 s: start on blue, press key 3 (yellow) at about 10 s, *Next random* (key N) at about 20 s, then stop and save. The line under the field lists the changes during the recording.
   e. Mode *Random*, untick *In arena* for blue: press N about ten times; only red and yellow may appear. Save or discard a demo and check that a new target is picked by itself.
6. Check the two saved files in the pixi environment (raw folder `~/rwr_humble_ws/data/raw/<test session>/`; the first demo is the panel-off one):
   ```bash
   pixi run python - <<'PY'
   import glob, json, h5py, sys
   sys.path.insert(0, "/home/" + __import__("getpass").getuser() + "/Projects/rwr_system/src/logger")
   from syncronize_data import sample_and_sync_h5
   import yaml
   cfg = yaml.safe_load(open(glob.glob("/home/*/Projects/rwr_system/experiments/cfgs/logger/datacollection_right.yaml")[0]))
   for f in sorted(glob.glob("/home/*/rwr_humble_ws/data/raw/s94_*/*.h5")):
       meta = json.load(open(f[:-3] + ".meta.json"))
       with h5py.File(f) as h:
           g = h.get("/task_description")
           texts = [g[k][()] for k in sorted(g, key=int)] if g else []
       print(f.rsplit("/", 1)[1], "| messages:", len(texts), "| first/last:", texts[:1], texts[-1:], "| meta task_command:", meta.get("task_command", {}).get("changes"))
       if texts:
           sample_and_sync_h5(cfg["keys_and_topics"], cfg["topics_and_types"], f, "/tmp/tc_check.h5", 10, False, None)
           with h5py.File("/tmp/tc_check.h5") as p:
               x = p["observations/task_onehot"][:]
               print("   frames", len(x), "| frames per class (red, blue, yellow):", x.sum(0).tolist(), "| changes at frames:", [i for i in range(1, len(x)) if (x[i] != x[i - 1]).any()])
   PY
   rm -f /tmp/tc_check.h5
   ```
   Expected: the panel-off demo has 0 messages and no `task_command` in its meta; the 30 s demo has about 150 messages, `task_command.changes` with 3 entries (start blue, manual yellow at about 10 s, random at about 20 s), and the frame counts and change frames match those times (10 frames per second). Adjust the session pattern `s94_*` if the test session has another number.
7. Restart APE once more (ask the person first). The panel must come back in the state it was left in (on/off, mode, *In arena*), and *After stopping a recording* must still show its old choice.
8. Existing policies still run (the inference node changed). Ask the person first: the policy launch moves the hand to neutral. Stop the station launch, start the newest previewed checkpoint in card 4 **in preview**, press *Start policy* for about 20 s, then *Stop policy*. The Live view must show the policy's outputs (dashed line) as before, the launch log must show no "target command" lines, and card 4 must not say *Takes the target-colour command*. Do it once with the Target panel off and once with it on. Stop the launch.
9. Press *Discard* on every demo of the test session, so none of them enters a dataset. Then, with the person's OK, *Clear transferred demos* for the test session only.
10. If any step fails, or APE behaves differently from `main` with the panel off: stop, ask the person, `git switch main && git merge --ff-only origin/main`, restart APE, and report what happened. Leave the test session's files as they are.
11. If everything passed: stay on `task-command` (with the panel off it behaves like `main`). Tell the person: switch the panel on only for bonus-subtask recordings; change the target only with the hand empty, right after a release, and wait about a second before reaching; both gloves are worn, so the second person presses the keys. Those recordings only get `observations/task_onehot` on the Training machine once its after-transfer step syncs with this branch (that is the Training machine's part, not this PC's).
Report back in `ROBOT_PC_STATE.md`:
- the branch and commit before step 2, and the commit of `task-command` used;
- the results of steps 3, 4, 5a–e, 7 and 8 (pass or what happened), and the output of step 6;
- whether the live view, the stream rates or the arm stalled during any recording;
- if step 10 was needed: what failed and which branch APE runs on now;
- anything blocked, and why.

## 2026-11-29-01: Live cube count as a badge in the Live view
Why: the live count of placed cubes was only a small line of text at the bottom of the workspace image. The person wants it visible in the Live view while a policy runs. Commit `75be9bb` (on `main`; `task-command` points to the same commit) adds a large badge in the top right of the workspace camera. During an evaluated run it shows the cubes placed and the run time; after 3:00 it also shows the count within the first 3:00 and gets an amber border. It is dimmed and says "preview: not a run" or "since launch, not a run" during a preview or before *Start policy*, and it flashes green when the count goes up. The count is no longer written into the image itself (colour, floor outline, cube ring and path stay). Only `ape_ui/static/index.html` and `ape_ui/server.py` changed; the counting rule is unchanged.
Steps:
1. Between two sessions. Ask the person at the station before step 3: it restarts APE, and a restart stops every launch APE started. No policy may be running, no demo may be being recorded or saved, and no *Transfer*, *Clear* or evaluation upload job may be running.
2. In the `rwr_system` checkout APE runs from (`~/Projects/rwr_system`): `git status --short`. If it lists changes to tracked files under `ape_ui/`, `src/logger/`, `experiments/` or `CLAUDE.md`, stop and report them (blocked); do not commit, stash or discard them. Note the branch and commit (`git status -sb`, `git log -1 --oneline`). The branch should be `main` or `task-command`; on any other branch, stop and report it (blocked). Then `git fetch origin && git merge --ff-only origin/<that branch>`; `git log -1 --oneline` must show `75be9bb` or a later commit, and `grep -c renderCamCount ape_ui/static/index.html` must print a number above 0. If the fast-forward is refused, stop and report the message (blocked).
3. Restart APE (`ape_ui/run.sh`, with its full path). Reload the page (Ctrl+Shift+R). With no policy launch running, the workspace image must show no badge.
4. Check without motion if the person agrees: start the newest checkpoint in card 4 **in preview** (the policy launch moves the hand to neutral: ask first). The badge must appear in the top right of the workspace image, show "counter starting…" for a few seconds, then a dimmed number with "preview: not a run". Put the cube on its surface by hand: the number must go up by one and the badge flash green. Stop the launch: the badge must disappear.
5. The badge during a live run is checked with the next live policy run the team does anyway (two people, one at the stop button). It shows the same number as card 5's timer line. Nothing extra needs to be run for this instruction.
6. If APE does not start, or the page or the Live view behaves differently from before apart from the badge: `git switch --detach <commit noted in step 2>`, restart APE, and report what happened.
Report back in `ROBOT_PC_STATE.md`:
- the branch and commit before step 2, and the commit after it;
- the results of steps 3 and 4 (pass or what happened; step 4 "not done" if the person did not want a preview now);
- after the next live run, whether the badge matched card 5's count and the run's saved count;
- anything blocked, and why.

## 2026-11-30-01: Cube tracker and *Auto next* in the Target panel (branch `cube-tracker`)
Why: for subtask 2.3 the second person had to press *Next random* after every release, a median 1.4 s after it in s20. Branch `cube-tracker` (`35fe464`, = `main` / `task-command` `d35f312` plus one commit) adds two things to the *Target command* panel. (1) A cube tracker line: from the wrist camera and the hand command it shows the colour of the cube in the hand, and what the last hand opening was: *placed* (the target cube, opened over the surface of its colour), *wrong cube*, *opened away from its surface*, or *no cube in the hand*. (2) A checkbox *Auto next when the cube is placed*, **off by default**, Random mode only: on *placed* APE sets the next random target at once; after any other opening the target stays. With the checkbox off and with the panel off, APE publishes and records exactly as before. Only `ape_ui/` changed (`place_detect.py` new; `server.py`, `target.py`, `static/index.html`, `README.md`); no ROS package, logger config or inference node changed, so no `colcon build` is needed. Details: `ape_ui/README.md`, Operate card, *Target command*. Tested on the Training machine without ROS only: the recordings s19 + s20 replayed through this code gave *placed* at 93 of 95 releases and at none of the 3 failed attempts; never run with ROS, in a browser or on a policy run. This instruction exists only on branch `cube-tracker`, not on `main`; the report goes into `ROBOT_PC_STATE.md` on `main` as always.
Steps:
1. Between two sessions. Ask the person at the station before step 4: it restarts APE, and a restart stops every launch APE started. No policy may be running, no demo may be being recorded or saved, and no *Transfer*, *Clear* or evaluation upload job may be running.
2. In the `rwr_system` checkout APE runs from (`~/Projects/rwr_system`): `git status --short`. If it lists changes to tracked files under `ape_ui/`, `src/`, `experiments/` or `CLAUDE.md`, stop and report them (blocked); do not commit, stash or discard them. Note the branch and commit (`git status -sb`, `git log -1 --oneline`). Then `git fetch origin` and `git merge-base --is-ancestor HEAD origin/cube-tracker && echo contained`: it must print `contained` (the branch has everything this checkout has). If it does not, stop and report the noted commit (blocked). Then `git switch -c cube-tracker --track origin/cube-tracker`. `git status -sb` must show `## cube-tracker...origin/cube-tracker` and `ls ape_ui/place_detect.py` must find the file; if not, `git switch <the noted branch>` and stop (blocked).
3. Environment check, in `~/rwr_humble_ws`: `pixi run python -c "import sys; sys.path.insert(0, '$HOME/Projects/rwr_system/ape_ui'); import cv2, numpy, place_detect as p; print(p.OWN_SHARE, p.look(numpy.zeros((540, 960, 3), numpy.uint8)))"` must print `0.2` and two lists of three zeros. If it fails: `git switch <the noted branch>`, stop (blocked).
4. Restart APE (`~/Projects/rwr_system/ape_ui/run.sh`, with its full path) and reload the page (Ctrl+Shift+R). Check without a launch: `curl -s localhost:8765/api/status | python3 -c "import json,sys; s=json.load(sys.stdin); print('target_auto' in s['features'], s['operate']['target']['auto'], s['operate']['target']['tracker']['fresh'])"` prints `True False False`. Switch the Target panel on: under the mode row there is an unticked checkbox *Auto next when the cube is placed* and a line "Cube tracker: waiting for the wrist camera and the hand command (start the launch)." In mode *Manual* the checkbox is greyed out. Leave the panel as the team had it.
5. The tracker with the robot. This needs the station launch and teleoperation, so the usual two people, one at the stop button; ask first. Do it at the start of the team's next bonus session, with the three cubes in the arena, panel on, mode *Random*, and **without recording** for a to c.
   a. Hand open, teleop running: the line says "Cube tracker: hand open". Close the hand on a cube: within about half a second it names that cube's colour ("… cube in the hand"). Try each of the three colours once.
   b. *Auto next* **off**. Do about 10 normal relocations of the target colour (press N after each as before). After each release the line must say "last opening … **placed** (<colour>)" and the count "placed" must go up by one. Note how many of the releases were not seen as placed, and what the line said instead.
   c. Three deliberate failures, the target must be named as kept each time: close the hand on nothing and open it ("no cube in the hand"); grasp the target cube, lift it and put it back on the wooden floor ("opened away from its surface"); grasp a cube of another colour and release it on its own surface ("wrong cube").
   d. *Auto next* **on**. Do about 15 relocations, always of the colour the field shows. The field must change to the next target within about half a second of each release, without a key press (it can pick the same colour again). If a release is not seen, press N and count it. Count also every change that happened although no cube was placed. Watch the stream rates and the Live view: they must be as smooth as before.
   e. Record one short demo (about 60 s, in a test session such as `s95_<date>_test`) with *Auto next* on and save it. Its `.meta.json` must have `task_command.auto_next: true` and changes with `"source": "auto"` at the release times: `python3 -c "import json,glob; m=json.load(open(sorted(glob.glob('$HOME/rwr_humble_ws/data/raw/s95_*/*.meta.json'))[-1])); print(m['task_command']['auto_next'], [(c['t'], c['colour'], c['source']) for c in m['task_command']['changes']])"`. Then press *Discard* on that demo, so it enters no dataset.
6. Policy runs: nothing extra needs to be run for this instruction. When the team runs a policy that takes the target-colour command (card 4 says so) with *Auto next* on, note per run: cubes placed by the tracker's count, changes of the target although no cube was placed, and placed cubes after which the target did not change (N was needed). The policy has only been trained on commands that change about a second after the release, so also note if it hesitates or returns to the surface right after an automatic change.
7. If APE does not start, the page or the Live view behaves differently from before apart from the new line and checkbox, or recordings stall: untick *Auto next*, `git switch <the noted branch>`, restart APE (ask first), and report what happened.
8. If everything passed: stay on `cube-tracker`. Tell the person that *Auto next* is their choice per session, that it stays as set across restarts, and that N remains the fallback.
Report back in `ROBOT_PC_STATE.md`:
- the branch and commit before step 2, and the commit of `cube-tracker` used;
- the results of steps 3 and 4 (pass or what happened);
- step 5: a (pass, or which colour was not named), b (releases seen as placed out of how many; what the line said for the others), c (the three texts shown, and whether the target stayed), d (changed by itself out of how many releases; N needed how often; changes without a placed cube), e (the printed line);
- whether the Live view, the stream rates or a recording stalled with the tracker running;
- step 6, after the first such policy runs: the three counts per run and anything odd right after an automatic change;
- which branch APE runs on at the end, and anything blocked, and why.

## 2026-11-30-02: `cube-tracker` is merged into `main`: do 2026-11-30-01 on `main`
Why: at the person's request `cube-tracker` was merged into `main` on 2026-11-30 (`7d973ec`), after 2026-11-30-01 was written. `main` now holds the cube tracker and *Auto next* together with the placement guide (`be6d0c2`); branch `cube-tracker` alone does not have the placement guide. So 2026-11-30-01 is carried out on `main`, and its sentence "exists only on branch `cube-tracker`" no longer holds. Checked on the Training machine on the merged tree, without ROS: the Target panel tests, the cube tracker tests, the placement guide tests and the evaluation test pass.
Steps:
1. Do 2026-11-30-01 with these changes to its step 2, everything else as written. After `git fetch origin`, the check is `git merge-base --is-ancestor HEAD origin/main && echo contained`; it must print `contained`, otherwise stop and report the noted commit (blocked). Then, if the checkout is on `main`: `git merge --ff-only origin/main`; if it is on another branch: `git switch main && git merge --ff-only origin/main`. `git status -sb` must show `## main...origin/main`, `git log -1 --oneline` must show `7d973ec` or a later commit, and `ls ape_ui/place_detect.py ape_ui/placement.py` must find both files. If any of this fails, `git switch <the noted branch>` and stop (blocked).
2. In its step 4, the feature check must also find the placement guide: `curl -s localhost:8765/api/status | python3 -c "import json,sys; f=json.load(sys.stdin)['features']; print('target_auto' in f, 'placement' in f)"` prints `True True`.
3. In its steps 7 and 8, read "`cube-tracker`" as "`main`": on a problem go back to the commit noted in step 2 (`git switch --detach <that commit>` if it was on `main`), and if everything passed stay on `main`.
Report back in `ROBOT_PC_STATE.md`: as asked in 2026-11-30-01, under both IDs, with the commit of `main` used.

## 2026-11-30-03: Placement guide in the Operate card (on `main`)
Why: on 29 Nov the policies placed about 85 % of their grasp attempts with the cube in the floor interior, but only about half with the cube at the foot of a surface or on one, and the teleop data is thin there. The next sessions fill those places with cubes put down by hand (Session 21 foot of and on the surfaces, 22 recovery, 23 the sparse parts of the wooden floor). Commit `be6d0c2` (on `main`, which since `7d973ec` also holds the cube tracker of 2026-11-30-01 and -02) adds a *Placement guide* panel above *Demo labels*, **off by default**: it shows in the workspace image where to put the cube next, checks from the camera whether the cube lies there, and keeps a map of where cubes have been. Modes: *Single P&P* (cube colour; *Foot of surface*, *On surface* or *On wood*; the surface), *Recovery* (the same plus the start pose *Cube under thumb*, *Cube under 4 fingers* or *Cube at fingertips*) and *Continuous run* (no targets; the cube's resting places are logged while a recording runs). The overlay is drawn by the page over the image, never into it, so recordings cannot contain it. Each saved demo gets `placement` in its `.meta.json` and a line in `data/placements.csv`. `ape_ui/README.md`, section Use, describes it. It was tested on the Training machine only, without cameras or ROS (`tests/test_placement.py`; the detection on the first frames of 135 recorded single relocations found the arena in all and the cube in 104), so this instruction is its first run with the cameras.
Steps:
1. Between two sessions, before Session 21. It can be done together with 2026-11-30-01/-02: steps 2 and 4 here are the same switch to `main` and the same restart. Ask the person at the station before step 4: it restarts APE, and a restart stops every launch APE started. No policy may be running, no demo may be being recorded or saved, and no *Transfer*, *Clear* or evaluation upload job may be running.
2. In the `rwr_system` checkout APE runs from (`~/Projects/rwr_system`): `git status --short`. If it lists changes to tracked files under `ape_ui/`, `src/`, `experiments/` or `CLAUDE.md`, stop and report them (blocked); do not commit, stash or discard them. Note the branch and commit (`git status -sb`, `git log -1 --oneline`). Then `git fetch origin` and `git merge-base --is-ancestor HEAD origin/main && echo contained`: it must print `contained` (`main` has everything this checkout has). If it does not, stop and report the noted commit (blocked). Then, if the checkout is on `main`: `git merge --ff-only origin/main`; if it is on another branch: `git switch main && git merge --ff-only origin/main`. `git log -1 --oneline` must show `7d973ec` or a later commit, and `ls ape_ui/placement.py ape_ui/placement_history.json ape_ui/static/placement_view.js` must list the three files. If any of this fails, `git switch <the noted branch>` and stop (blocked).
3. Environment check, in `~/rwr_humble_ws`: `pixi run python -c "import sys; sys.path.insert(0, '$HOME/Projects/rwr_system/ape_ui'); import cv2, numpy, placement as p; print(p.edge_points('red', p.FLOOR_CM, 'foot')[0], len(p.wood_cells(p.FLOOR_CM)), p.locate(numpy.zeros((270, 480, 3), numpy.uint8), 'red', p.Arena(p.FLOOR_CM), 1.0))"` must print `(22.8, 3.2) 24 None`. If pytest is importable there, also `pixi run python -m pytest -q -k "not server" ~/Projects/rwr_system/ape_ui/tests/test_placement.py` (8 tests, drawn images only, nothing is sent anywhere); leave the server test out on this PC. If the first command fails: `git switch <the noted branch>`, stop (blocked).
4. Restart APE (`~/Projects/rwr_system/ape_ui/run.sh`, with its full path) and reload the page (Ctrl+Shift+R). Check without a launch: `curl -s localhost:8765/api/status | python3 -c "import json,sys; s=json.load(sys.stdin); print('placement' in s['features'], s['placement']['mode'], s['placement']['counts']['history'])"` prints `True off 1712`. The Operate card shows *Placement guide* above *Demo labels* with *Off* selected, and the workspace image has no overlay.
5. With the cameras, no teleoperation yet. The cameras run with the station launch, which moves the hand to neutral when it starts: ask the person first. Leave the arm where it is (it may be in the view). Select *Single P&P*, cube *red*, *Foot of surface*, surface *white*.
   a. Within a few seconds the big line names a target ("Red cube at the foot of the white surface · 1 of 8, round 1") and the workspace image shows a thin white grid on the wooden floor, eight small circles along the white edge and a dashed square at the first one. Judge by eye: the grid's outer lines must lie on the floor's four edges, within about half a cube. Note what the grey line under the buttons says about edges "carried along". If the box says "Arena not found in the image", or the grid is off by more than half a cube, note it and how the arm stood, then try once more with the arm moved by hand or by teleop out of the camera's view (ask first).
   b. Put the red cube on the dashed square by hand. A light-blue ring must sit on the cube, the box must give its distance from the target, and within 1.5 cm the square turns solid green and the box says "On target". Move the cube about 5 cm away: the distance must follow within a second or two. Try the same once with the blue and once with the yellow cube (switch *Cube*).
   c. Map: the layer buttons *Plan*, *All*, *Guided*, *Misses* each draw the arena from above; *All* shows a number in every floor cell. Note anything that looks broken (overlapping text, a map that does not fit its column).
   d. Own colour: *Cube* blue, *On surface*, surface blue; put the blue cube low on the blue surface. The box is expected to say "Cube not seen". Press *Point at the cube*, click on the cube in the workspace image: a yellow ring must appear there and the box must give a distance. Then put the red cube right at the foot of the red surface (*Foot of surface*, red) and note whether the camera finds it or it needs the click too.
   e. Measure with a ruler and report, in cm: the wooden floor from the white surface's edge to the red surface's edge, from the blue surface's edge to the yellow surface's edge, and one cube edge. The guide assumes 26 × 33 and 5.5. If the floor differs by more than 1 cm, add `"arena_floor_cm": [<white-to-red>, <blue-to-yellow>]` to `ape_ui/static/local/station.json` and restart APE at a convenient moment (ask first); the targets and the map then use it.
   f. Optional, only if the person agrees to move the arena: push it about 3 cm aside. The grid must follow within a few seconds. Put the arena back on its marks.
6. One recorded demo. This needs teleoperation, so the usual two people, one at the stop button; ask first. In a test session such as `s95_<date>_test`, *Single P&P*, red, *Foot of surface*, white, cube on the target: record one short pick and place and save it. Then: the target line must have moved to "2 of 8"; `python3 -c "import json,glob; m=json.load(open(sorted(glob.glob('$HOME/rwr_humble_ws/data/raw/s95_*/*.meta.json'))[-1])); print(m['placement']['placements'])"` prints one entry with `where` foot, `surface` white, a measured `x`, `y` and `off_cm`; `tail -1 ~/rwr_humble_ws/data/placements.csv` shows the same placement with the session and file name; the *Demo labels* show colour red and a cube cell such as `foot white 1`. Watch the stream rates and the Live view while the guide is on: they must be as smooth as before. Afterwards press *Discard* on that demo so it enters no dataset, press *Back* once in the panel, and, if the person agrees, delete the `s95` line from `data/placements.csv` so the test does not count in the map.
7. If APE does not start, the page or the Live view behaves differently from before apart from the new panel and overlay, or recordings stall: set the guide to *Off*; if that is not enough, `git switch <the noted branch>` (or `git switch --detach <the noted commit>`), restart APE (ask first), and report what happened.
8. If steps 4 to 6 passed: stay on `main`. Tell the person that the guide is their choice per session and stays as set across restarts; that the target moves on only when a demo is saved; that a cube on the surface of its own colour needs *Point at the cube*, or can be recorded without it (the demo is then logged without a measured position); and that after turning the arena every edge should be in the camera's view once.
Report back in `ROBOT_PC_STATE.md`:
- the branch and commit before step 2, and the commit of `main` used;
- the results of steps 3 and 4 (pass or what happened);
- step 5: a (does the grid lie on the floor; which edges were carried along; whether the arm had to leave the view), b (ring and distance per colour: pass or what happened), c, d (blue on blue: not seen as expected and the click worked; red at the foot of red: found or not), e (the three lengths; whether `arena_floor_cm` was set), f (done or not, and whether the grid followed);
- step 6: the printed placement, the `placements.csv` line, whether the labels followed, and whether the Live view, the stream rates or the recording stalled;
- which branch APE runs on at the end, and anything blocked, and why.

## 2026-12-04-01: Colour switch for graded runs (branch `colour-switch`)
Why: in a graded run of subtask 2.2 the cube colour is chosen at random before the run and stays the same; the operator may not tell the policy the colour. Red-only policies placed far more red cubes than the all-colour ones (0.79-0.83 vs 0.46-0.54 placed per attempt), while the all-colour policies are as good or better on blue and yellow. With the new *Colour switch* in card 4 a launch loads two policies (the all-colour one chosen as usual, plus a red one); at *Start policy* APE looks at the workspace camera for 0.5 s (5 images, up to 1 s if unclear) and starts the red policy for a red cube, the all-colour policy for a blue or yellow cube, an unclear picture or no image. Branch `colour-switch` = `ape-recovery` plus one commit (`801a31a`) plus this instruction; nothing of `ape-recovery` is left out. Described in `ape_ui/README.md` (card 4, *Colour switch*). Tested on the Training machine only, without ROS (`ape_ui/tests/test_colour_switch.py`; the detector gave no wrong colour on 253 uploaded robot trials and 600 demos, run through APE's own image path; two policies were loaded in one process there and stayed independent, about 5 GB of GPU memory). The inference node and the launch file have never run with ROS with two policies, so step 4 is their first start.

Rules for this instruction: ask the person at the station before every restart (APE, a launch) and before every arm or hand motion. Every live step needs two people, one with a hand on the stop button. Nothing here deletes data.

Steps:
1. Between two sessions, with no launch running. rwr_system: `git status --short` clean apart from `handoff/` (if not, report and stop); note the branch and `git log -1 --oneline`. rwr_il stays as it is (`manifest-columns` with the quaternion fix).
2. `git fetch origin && git merge-base --is-ancestor HEAD origin/colour-switch && echo contained`: must print `contained` (everything this checkout has is in `colour-switch`; if not, report the missing commits and stop). Then `git switch -c colour-switch --track origin/colour-switch` and `git log --oneline -3`: `801a31a` must be among the commits shown or below them (`git merge-base --is-ancestor 801a31a HEAD && echo ok`). From now on this checkout tracks `colour-switch`; reports go there with `git pull --rebase && git push` as before. Checks: `ls ~/Projects/rwr_system/ape_ui/colour_switch.py` lists it; `grep -c red_policy_ckpt_path ~/Projects/rwr_system/experiments/launch/run_policy_inference.launch.py ~/Projects/rwr_system/experiments/model_inference_node.py` prints numbers above 0; `ls -l ~/rwr_humble_ws/install/experiments/share/experiments/launch/run_policy_inference.launch.py ~/rwr_humble_ws/install/experiments/lib/experiments/model_inference_node.py` shows symlinks (plain files need `pixi run colcon build --symlink-install --packages-select experiments`; ask first, builds only).
3. Restart APE (ask first). `curl -s localhost:8765/api/status | python3 -c "import json,sys; i=json.load(sys.stdin)['procs']['inference']; print('red_run' in i, 'switch_now' in i)"` prints `True True`. Card 4 shows a *Colour switch* box under Run / Checkpoint; ticking it shows a second Run / Checkpoint pair "for a red cube" and an explanation. Untick it again: with the box off everything is as before.
4. Preview with the switch (ask first: the launch moves the hand to neutral). Card 4: Run / Checkpoint = **Ohm** (`20261202-104521_all3_s02-s16_s18_s21-s22_f9fc_tumble_v1_act`, `best_model`); tick *Colour switch*, red policy = **Noether** (`20261202-104434_red_s02-s09_s18_s21-s22_f9fc_tumble_v1_act`, `best_model`) (the person may choose another pair; note which). *Start preview*.
   a. The log (card 4, *Log*) must show "About to load the red policy of the colour switch" after the first policy, and no `[ERROR]`. Note how long until the card says the policy is loaded (expected: about twice as long as one policy) and `nvidia-smi --query-gpu=memory.used,memory.total --format=csv` once loaded (two policies on the 8 GB GPU). If the launch fails (for example CUDA out of memory), copy the first error lines and stop (blocked).
   b. Detection while nothing runs: card 4 shows a *Colour switch* note: "The workspace camera shows now: … would start …". With the arm at the center pose (Operate card *Move to center* if it is not; ask first), put in turn: a red cube in the middle of the floor, a red cube at the foot of the red slope (touching it), a red cube in a corner far from the red slope, a blue cube, a yellow cube, no cube. For each, wait 3 s and note what the note says (also `curl -s localhost:8765/api/status | python3 -c "import json,sys; print(json.load(sys.stdin)['procs']['inference']['switch_now'])"`). Expected: red → red policy (the red cube at the foot of the red slope may be "unclear" → all-colour); blue, yellow, no cube → all-colour, never red. **If a blue or yellow cube is ever shown as red, stop here (blocked) and report it with a screenshot of the Live view: no live run.** If it is daylight, note that too.
   c. Preview start: red cube in the middle, *Start policy*. The toast and the note must say "Colour switch: red cube … the red policy runs", and the log "Policy started. Running the red policy: …Noether…". Let it run 10 s, *Stop policy*. Then a blue cube: "Running the main policy". Preview runs are not evaluated.
   d. *Stop* the launch.
5. Live runs (ask first; two people). The same pair, *Start live*. Then for each colour red, blue, yellow (in this order): arm to the center pose (*Move to center*), put the cube at a spot you would choose for a graded run, *Start policy*, let it run 30 s, *Stop policy*. Note for each run: the colour the card says was seen and which policy ran, the time from the press until the arm started to move (expected about 0.5 s more than without the switch), and the cubes placed (card 5). Then print the three runs: `python3 -c "import json,glob; fs=sorted(glob.glob('$HOME/rwr_humble_ws/data/eval/*/*/*/trial.json'), key=lambda f: f.split('/')[-2])[-3:]; [print(t['id'], t['run'][:16], (t.get('colour_switch') or {}).get('colour'), (t.get('colour_switch') or {}).get('policy'), (t.get('colour_switch') or {}).get('frames'), (t.get('colour_switch') or {}).get('seconds'), (t.get('result') or {}).get('placed')) for t in (json.load(open(f)) for f in fs)]"`: the red run must be filed under Noether (`20261202-104434…`) with `red red 5`, the blue and yellow runs under Ohm (`20261202-104521…`) with `other`. Card 5 lists them with "switch: <colour>" after the policy. `python3 -c "import csv; r=list(csv.DictReader(open('$HOME/rwr_humble_ws/data/eval/trials.csv')))[-3:]; print([(x['id'], x['switch_colour'], x['switch_policy']) for x in r])"` shows the same. *Stop* the launch.
6. If APE does not start, a launch does not come up, the card or the log disagree with what the camera shows, or anything moves unexpectedly: stop the launch, `git switch <the branch noted in step 1>`, restart APE (ask first), and report.
7. If steps 3 to 5 passed: stay on `colour-switch`. Tell the person: the switch is per launch (tick *Colour switch* and choose the red policy before *Start live*; with the box off nothing changes); the decision is made at every *Start policy* from the camera and shown in card 4; a red cube touching the red slope or hidden by the hand can come out unclear and then the all-colour policy runs; the arena must be at its marked position; each evaluated run is kept under the policy that ran; in recovery mode a restart after a take-over decides again from the camera. Which red and all-colour policies to use for the graded runs is the team's choice after the final evaluations.

Report back in `ROBOT_PC_STATE.md`:
- the branch and commit before and after step 2; build or symlink;
- step 3 (printed line, the box seen);
- step 4: a (load time, GPU memory, errors), b (for each placement what the note said; daylight or night), c (both starts);
- step 5: for each colour: seen, policy, start delay, cubes placed; the printed lines;
- which branch APE runs on at the end, the pair used, and anything blocked, and why.

## 2026-12-07-01: rwr_il branch `task-command-focus-robot` for the new bonus policy (Run 51)
Why: the new bonus policy (Run 51, `20261207-004419_cmd_s19-s20_s30-s31_raw_v1_act`, training on the Training machine until about 10:00) was trained with new code (`task_command.focus`: the command is also added to every image token, plus a next-grasp-position loss). The rwr_il checkout here (`manifest-columns`) cannot load it: it fails with `ACT._init_algo() got an unexpected keyword argument 'cmd_film'`. Branch `task-command-focus-robot` = `manifest-columns` (with the quaternion sign fix `ea0483b` and the live-archive scan) plus that code plus `scripts/check_policy_load.py`. Every older policy runs on it unchanged: on the Training machine Ohm and Watt gave exactly the same actions as on `manifest-columns` (difference 0.0), and Run 51 loads only on the new branch. So this is one switch, after which every policy runs from the same checkout; no switching back and forth per policy. rwr_system is not touched (the inference node already sends the command to policies with `task_command.enabled`, as for Watt).

Rules for this instruction: nothing here moves the robot or deletes data. Steps 1-4 need no launch running in either APE (8765 or 8766), because a running launch keeps the code it started with and step 4 uses the GPU. APE itself needs no restart (each policy launch imports rwr_il afresh).

Steps:
1. `cd ~/Projects/rwr_il && git status --short` must print nothing (if not, report the lines and stop). Note `git branch --show-current` and `git log -1 --oneline` (expected: `manifest-columns`, `ea0483b`).
2. `git fetch origin && git merge-base --is-ancestor HEAD origin/task-command-focus-robot && echo contained` must print `contained` (if not, report `git log --oneline origin/task-command-focus-robot..HEAD` and stop). Then `git switch -c task-command-focus-robot --track origin/task-command-focus-robot` (with `--track origin/...`, because `upstream` exists too) and `git log --oneline -3`: `87b1af3` and `e9c2293` on top.
3. In the ROS environment: `cd ~/rwr_humble_ws && pixi run python -c "import inspect, srl_il, srl_il.common.command_focus, srl_il.algo.act as a; print(list(srl_il.__path__), 'cmd_film' in inspect.signature(a.ACT._init_algo).parameters)"` must print a path under `~/Projects/rwr_il/srl_il` and `True`.
4. Load check (no launch running; uses about 2 GB of GPU per policy, one at a time): `cd ~/rwr_humble_ws && pixi run python ~/Projects/rwr_il/scripts/check_policy_load.py 20261202-104521 20261205-085156`. Expected (Ohm, then Watt with the three commands; on this grey test image Watt's three lines are nearly equal, that is normal):
   ```
   20261202-104521 command - xyz [0.598, -0.064, 0.274]
   20261205-085156 command red xyz [0.54, 0.037, 0.265]
   20261205-085156 command blue xyz [0.54, 0.038, 0.265]
   20261205-085156 command yellow xyz [0.54, 0.036, 0.265]
   ```
   Up to 0.002 off in a value is fine (other GPU). A policy that is not on this PC prints "not found on this machine"; then give another run id that is here (any policy; note its lines). A `LOAD FAILED` or a value more than 0.002 off: go back (step 6) and report.
5. Run 51 itself only when the person asks to pull it (the Training machine says when training has finished and which checkpoint; usually `best_model` + the final one). Pull it like Watt into `~/rwr_humble_ws/policies/`, then `pixi run python ~/Projects/rwr_il/scripts/check_policy_load.py 20261207-004419`: it must load and print three lines (red, blue, yellow) whose positions differ by a few cm. On the robot it is used like Watt: Target panel on, card 4 says it takes the command.
6. Going back, if anything fails: `cd ~/Projects/rwr_il && git switch manifest-columns` (everything that ran before runs again; only Run 51 cannot load).
7. If steps 1-4 passed: stay on `task-command-focus-robot`. Tell the person: every policy, old and new, runs from this branch; no switching per policy.

Report back in `ROBOT_PC_STATE.md`:
- rwr_il branch and commit before (step 1) and after (step 2), and the setup table row for `rwr_il`;
- the line printed in step 3;
- the lines printed in step 4 (and which run ids, if others were used);
- whether Run 51 was pulled and checked (step 5), with its lines;
- anything blocked, and why.
