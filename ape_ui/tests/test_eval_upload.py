"""Folder layout of the evaluated runs and their upload, without ROS, the robot or a second machine:
    python tests/test_eval_upload.py        (needs numpy and rsync 3.2.3 or newer; a local folder stands in for the Training machine)
Checks: new runs are saved in <policy run>/<checkpoint>/<run id>/, old flat runs are moved there, trials.csv names the
folder, the upload copies and verifies complete runs only, a changed trial.json is sent again, an existing video is
never overwritten, a file with other content on the Training machine is reported, and each run gets policy_log.h5:
the inference node's log without the images (needs h5py). video_deletion(): the videos and the player's copies of
verified runs are deleted here, nothing else, and not while the run is not verified or still being counted."""
import csv, json, os, shutil, sys, tempfile, time
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import eval_trials as E
import eval_upload as U

RSYNC = os.environ.get("APE_RSYNC") or shutil.which("rsync") or str(Path.home() / ".local/rsync/rsync")
FAILED = []
def check(name, ok, extra=""):
    print(("ok    " if ok else "FAIL  ") + name + (f"  [{extra}]" if extra and not ok else ""))
    if not ok: FAILED.append(name)

def old_run(folder, tid, run, ckpt):   # a run as APE saved it before the grouped layout
    d = folder / tid; d.mkdir(parents=True)
    for name in ("oakd_front_view.mp4", "oakd_wrist_view.mp4", "signals.h5"): (d / name).write_bytes(os.urandom(2000))
    (d / "trial.json").write_text(json.dumps({"id": tid, "started": "x", "run": run, "ckpt": ckpt, "events": [], "duration_s": 10.0, "result": {"placed": 0}}, indent=1))

def upload(data, dest, *extra, keep_videos=True):   # the layout checks below need the videos here; video_deletion() tests without
    return U.main(["--data", str(data), "--local-dest", str(dest), "--rsync", RSYNC, "--log-root", str(Path(data).parent / "ws"),
                   *(["--keep-videos"] if keep_videos else []), *extra])

def node_log(path, steps=40, chunk=10, every=5):   # as experiments/model_inference_node.py writes it: step_<i>/{actions,observations,dbg}/<key>
    import h5py, numpy as np
    path.parent.mkdir(parents=True, exist_ok=True); rng = np.random.default_rng(1)
    with h5py.File(path, "w") as f:
        for i in range(steps):
            n = min(i // every + 1, chunk)   # the ensembling buffer grows until it holds `chunk` chunks
            f.create_dataset(f"step_{i}/actions/actions_arm", data=rng.normal(size=7).astype(np.float32))
            f.create_dataset(f"step_{i}/observations/qpos_hand", data=rng.normal(size=(1, 17)))
            f.create_dataset(f"step_{i}/observations/wrist_view_images", data=rng.random((1, 3, 224, 224)))
            f.create_dataset(f"step_{i}/dbg/aggr_buffer_actions_arm", data=rng.normal(size=(1, n, chunk, 7)).astype(np.float32))
            f.create_dataset(f"step_{i}/dbg/aggr_mask_actions_arm", data=rng.random((1, n, chunk)) > 0.5)
            if i % every == 0: f.create_dataset(f"step_{i}/dbg/step_raw_actions_arm", data=rng.normal(size=(1, chunk, 7)).astype(np.float32))

def grouped_run(ev, rel, logname=None):
    d = ev / rel; d.mkdir(parents=True)
    for name in ("oakd_front_view.mp4", "oakd_wrist_view.mp4", "signals.h5"): (d / name).write_bytes(os.urandom(2000))
    t = {"id": d.name, "started": "x", "run": rel.split("/")[0], "ckpt": "checkpoints/best_model.pth", "events": [], "duration_s": 10.0, "result": {"placed": 0}}
    if logname: t["inference_log"] = logname
    (d / "trial.json").write_text(json.dumps(t, indent=1)); return d

def deletion_guards():   # when the full inference log is kept
    import h5py, numpy as np
    tmp = Path(tempfile.mkdtemp(prefix="ape_eval_del_")); data, dest, ws = tmp / "data", tmp / "training_machine", tmp / "ws"; ev = data / "eval"
    a = "inference_logs/Curie_x-best_model/20261125-130000.hdf5"; b = "inference_logs/Curie_x-best_model/20261125-131000.hdf5"
    grouped_run(ev, "Curie_x/best_model/20261125-130000", a); node_log(ws / a)
    rb = grouped_run(ev, "Curie_x/best_model/20261125-131000", b); node_log(ws / b)
    U.make_policy_log(ws / b, rb / U.POLICY_LOG)
    with h5py.File(ws / b, "a") as f: f.create_dataset("step_40/actions/actions_arm", data=np.zeros(7, np.float32))   # the log has a step more
    outside = tmp / "elsewhere.hdf5"; node_log(outside); grouped_run(ev, "Curie_x/best_model/20261125-132000", str(outside))
    stray = ws / "inference_logs/Curie_x-best_model/20261125-125000.hdf5"; node_log(stray)   # a preview start: no run names it
    check("upload with --keep-inference-logs succeeds", U.main(["--data", str(data), "--local-dest", str(dest), "--rsync", RSYNC, "--log-root", str(ws), "--keep-inference-logs", "--keep-videos"]) == 0)
    check("--keep-inference-logs keeps the log", (ws / a).is_file())
    check("upload succeeds", upload(data, dest) == 0)
    check("a verified run's log is deleted", not (ws / a).exists())
    check("a log with another step count than policy_log.h5 is kept", (ws / b).is_file())
    check("a log outside <log-root>/inference_logs is kept", outside.is_file())
    check("a log no run names is kept, and so its folder", stray.is_file())
    shutil.rmtree(tmp)

def video_deletion():
    tmp = Path(tempfile.mkdtemp(prefix="ape_eval_vid_")); data, dest, ws = tmp / "data", tmp / "training_machine", tmp / "ws"; ev = data / "eval"
    a = grouped_run(ev, "Curie_x/best_model/20261203-100000")
    b = grouped_run(ev, "Curie_x/best_model/20261203-101000")
    c = grouped_run(ev, "Curie_x/best_model/20261203-102000")
    t = json.loads((b / "trial.json").read_text()); t["detection"] = {"state": "running"}; (b / "trial.json").write_text(json.dumps(t))
    copies = ws / "work/eval_previews" / a.name; copies.mkdir(parents=True); (copies / "oakd_front_view.mp4").write_bytes(os.urandom(500))
    other = ws / "work/eval_previews" / b.name; other.mkdir(parents=True); (other / "oakd_front_view.mp4").write_bytes(os.urandom(500))
    there = dest / "eval" / c.relative_to(ev) / "oakd_wrist_view.mp4"; there.parent.mkdir(parents=True); there.write_bytes(b"other content")
    check("--keep-videos keeps the videos", upload(data, dest) == 1 and (a / "oakd_front_view.mp4").is_file())
    check("upload without --keep-videos runs (one run not verified)", upload(data, dest, keep_videos=False) == 1)
    check("a verified run's videos are deleted here", not list(a.glob("*.mp4")))
    check("its trial.json, signals.h5 and policy files stay", (a / "trial.json").is_file() and (a / "signals.h5").is_file())
    check("its player copies are deleted", not copies.exists())
    check("the videos are on the Training machine", (dest / "eval" / a.relative_to(ev) / "oakd_front_view.mp4").stat().st_size == 2000)
    check("a run still being counted keeps its videos and copies", len(list(b.glob("*.mp4"))) == 2 and other.is_dir())
    check("a run not verified keeps its videos", len(list(c.glob("*.mp4"))) == 2)
    st = U.read_status(ev)["runs"]
    check("the status file records the deletion", st[a.name]["videos_deleted"]["files"] == ["oakd_front_view.mp4", "oakd_wrist_view.mp4"]
          and "videos_deleted" not in st[b.name] and "videos_deleted" not in st[c.name], str(st)[:300])
    t = json.loads((b / "trial.json").read_text()); t["detection"] = {"state": "done"}; (b / "trial.json").write_text(json.dumps(t))
    there.unlink()
    before = (dest / "eval" / a.relative_to(ev) / "oakd_front_view.mp4").stat().st_mtime_ns
    time.sleep(0.05); t = json.loads((a / "trial.json").read_text()); t["note"] = "after"; (a / "trial.json").write_text(json.dumps(t))
    check("the next upload succeeds for all three", upload(data, dest, keep_videos=False) == 0)
    check("then the other two runs' videos are gone too", not list(ev.glob("*/*/*/*.mp4")) and not other.exists())
    check("the copies on the Training machine are left alone", (dest / "eval" / a.relative_to(ev) / "oakd_front_view.mp4").stat().st_mtime_ns == before
          and len(list((dest / "eval").glob("*/*/*/*.mp4"))) == 6)
    check("a note changed after the deletion still arrives", json.loads((dest / "eval" / a.relative_to(ev) / "trial.json").read_text())["note"] == "after")
    check("the earlier deletion stays in the status file", U.read_status(ev)["runs"][a.name]["videos_deleted"]["files"] == ["oakd_front_view.mp4", "oakd_wrist_view.mp4"])
    shutil.rmtree(tmp)

def main():
    tmp = Path(tempfile.mkdtemp(prefix="ape_eval_upload_")); data, dest = tmp / "data", tmp / "training_machine"
    ev = data / "eval"
    old_run(ev, "20261125-114115", "Ampere_20261121-180315_s01_v1_act", "checkpoints/best_model.pth")
    old_run(ev, "20261125-114543", "Ampere_20261121-180315_s01_v1_act", "checkpoints/checkpoint_100.pth")
    old_run(ev, "20261125-115017", "Avogadro_20261123-224214_s01s02s03_v1_act", "checkpoints/best_model.pth")
    logname = "inference_logs/Avogadro_20261123-224214_s01s02s03_v1_act-best_model/20261125-115017.hdf5"   # this run's inference log is still there
    t = json.loads((ev / "20261125-115017/trial.json").read_text()); t["inference_log"] = logname; (ev / "20261125-115017/trial.json").write_text(json.dumps(t, indent=1))
    node_log(tmp / "ws" / logname); log_copy = tmp / "log_copy.hdf5"; shutil.copy(tmp / "ws" / logname, log_copy)   # the upload deletes the original once verified
    (ev / "20261125-120000").mkdir(); (ev / "20261125-120000" / "oakd_front_view.mp4").write_bytes(b"half")   # a run that was never saved
    T = E.EvalTrials(ev, ("oakd_front_view", "oakd_wrist_view"))
    check("old flat runs are listed before the move", len(T.trials()) == 3)
    check("the upload refuses to send flat runs", upload(data, dest) == 1 and not (dest / "eval").exists())
    moved, problems = T.migrate()
    check("3 runs moved, no problems", len(moved) == 3 and not problems, f"{moved} {problems}")
    want = ev / "Ampere_20261121-180315_s01_v1_act" / "checkpoint_100" / "20261125-114543"
    check("checkpoint folder is the file name without .pth", (want / "trial.json").is_file() and (want / "signals.h5").is_file())
    check("trial.json names its folder", T.get("20261125-114543").get("folder") == "Ampere_20261121-180315_s01_v1_act/checkpoint_100/20261125-114543")
    check("the unsaved folder stays where it is", (ev / "20261125-120000").is_dir())
    check("moving again changes nothing", T.migrate() == ([], []))
    check("video is found by run id", T.video("20261125-115017", "oakd_front_view").parent.parent.name == "best_model")
    rows = list(csv.DictReader(open(ev / "trials.csv")))
    check("trials.csv has the folder of each run", [r["folder"] for r in rows] == sorted(moved, key=lambda m: m.split("/")[-1]), str(rows))

    # a new run goes straight into the grouped layout
    tid = T.begin({"run": "Bohr_20261123-224905_s01s02s03_v1_act", "ckpt": "checkpoints/best_model.pth", "note": ""})
    new = ev / "Bohr_20261123-224905_s01s02s03_v1_act" / "best_model" / tid
    check("a new run is recorded in <policy run>/<checkpoint>/<run id>", new.is_dir() and T.current["folder"] == f"Bohr_20261123-224905_s01s02s03_v1_act/best_model/{tid}")
    T.cancel(); check("a cancelled run leaves no folder behind", not (ev / "Bohr_20261123-224905_s01s02s03_v1_act").exists())
    tid = T.begin({"run": "Bohr_20261123-224905_s01s02s03_v1_act", "ckpt": "checkpoints/best_model.pth", "note": ""})
    T.started(time.time()); T.feed("arm", [0.0] * 7); time.sleep(0.2)
    (new.parent / tid / "oakd_front_view.mp4").write_bytes(b"being recorded")
    check("the run being recorded is not sent", upload(data, dest) == 0 and not (dest / "eval" / "Bohr_20261123-224905_s01s02s03_v1_act").exists())
    T.finish("operator"); end = time.time() + 60
    while time.time() < end and (T.busy or (T.trials() and (T.trials()[0].get("detection") or {}).get("state") != "done")): time.sleep(0.2)
    saved = T.get(tid)
    check("the new run is saved with its folder", saved.get("folder") == f"Bohr_20261123-224905_s01s02s03_v1_act/best_model/{tid}" and len(T.trials()) == 4, str(saved)[:200])

    # upload
    check("upload of 4 runs succeeds", upload(data, dest) == 0)
    st = U.states(ev, T.trials())
    check("all 4 runs are uploaded and verified", sorted(st.values()) == ["uploaded"] * 4, str(st))
    check("same folders on the Training machine", (dest / "eval" / want.relative_to(ev) / "signals.h5").read_bytes() == (want / "signals.h5").read_bytes())
    check("trials.csv arrived, the status file and the unsaved folder did not", (dest / "eval/trials.csv").is_file() and not (dest / "eval" / U.STATUS_FILE).exists() and not (dest / "eval/20261125-120000").exists())
    import h5py, numpy as np
    pl = ev / "Avogadro_20261123-224214_s01s02s03_v1_act/best_model/20261125-115017/policy_log.h5"
    check("policy_log.h5 is written for the run with an inference log, and only for it", pl.is_file() and len(list(ev.glob("*/*/*/policy_log.h5"))) == 1)
    check("policy_log.h5 arrived on the Training machine", (dest / "eval" / pl.relative_to(ev)).read_bytes() == pl.read_bytes())
    with h5py.File(pl) as f, h5py.File(log_copy) as src:
        check("images are left out, the other observations kept", sorted(f["observations"]) == ["qpos_hand", "qpos_hand_step"] and "wrist_view_images" in f.attrs["left_out_images"])
        check("actions of all steps, unchanged", f["actions/actions_arm"].shape == (40, 7) and all(np.array_equal(f["actions/actions_arm"][i], src[f"step_{i}/actions/actions_arm"][()]) for i in range(40)))
        check("predicted chunks only for the steps in which the model ran", list(f["dbg/step_raw_actions_arm_step"][:]) == list(range(0, 40, 5)) and np.array_equal(f["dbg/step_raw_actions_arm"][3], src["step_15/dbg/step_raw_actions_arm"][()]))
        shp = f["dbg/aggr_buffer_actions_arm_shape"][:]
        check("the growing ensembling buffer keeps its real shape per step", f["dbg/aggr_buffer_actions_arm"].shape == (40, 1, 8, 10, 7) and list(shp[0]) == [1, 1, 10, 7] and list(shp[39]) == [1, 8, 10, 7])
        check("buffer and mask values unchanged", all(np.array_equal(f[f"dbg/{k}"][i][:, :shp[i][1]], src[f"step_{i}/dbg/{k}"][()]) for i in (0, 7, 39) for k in ("aggr_buffer_actions_arm", "aggr_mask_actions_arm"))
              and bool(np.isnan(f["dbg/aggr_buffer_actions_arm"][0][:, 1:]).all()))
    check("the node's full log is deleted after the verified upload, with its empty folder", not (tmp / "ws" / logname).parent.exists())
    check("the status file records the deletion", "inference_log_deleted" in U.read_status(ev)["runs"]["20261125-115017"])
    time.sleep(0.05); T.update("20261125-114543", {"note": "corrected after the upload"})
    st = U.states(ev, T.trials())
    check("a note changed after the upload shows as changed", st["20261125-114543"] == "changed" and list(st.values()).count("uploaded") == 3, str(st))
    video = dest / "eval" / want.relative_to(ev) / "oakd_front_view.mp4"; before = video.stat().st_mtime_ns
    check("second upload succeeds", upload(data, dest) == 0)
    check("the changed trial.json was replaced on the Training machine", json.loads((video.parent / "trial.json").read_text())["note"] == "corrected after the upload"
          and "corrected after the upload" in (dest / "eval/trials.csv").read_text())
    check("the video there was not touched", video.stat().st_mtime_ns == before and U.states(ev, T.trials())["20261125-114543"] == "uploaded")
    video.write_bytes(video.read_bytes() + b"x")   # another content under the same name on the Training machine
    check("a different file on the Training machine fails the upload", upload(data, dest) == 1)
    st = U.states(ev, T.trials())
    check("that run is marked, the others stay uploaded", st["20261125-114543"] == "different" and list(st.values()).count("uploaded") == 3, str(st))
    check("and it was not overwritten", video.read_bytes().endswith(b"x"))
    check("nothing was deleted here", len(T.trials()) == 4 and (want / "oakd_front_view.mp4").is_file())
    shutil.rmtree(tmp)
    deletion_guards()
    video_deletion()
    print("\n" + ("ALL PASSED" if not FAILED else f"{len(FAILED)} FAILED: " + "; ".join(FAILED)))
    return 1 if FAILED else 0

if __name__ == "__main__":
    sys.exit(main())
