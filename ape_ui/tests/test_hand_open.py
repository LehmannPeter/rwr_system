"""Move to center opens the hand and, with a live policy launch, holds it open until Start policy (2026-12-06).
Runs against mock_station.py on a test ROS domain (see test_torque.py). Env: MOCK_DIR (the mock's folder)."""
import sys, os, threading, time, json
OUT = os.environ["MOCK_DIR"]
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")); sys.argv = ["server.py", "--port", "8766"]
import server as S
assert S.ROS_ENV["ROS_DOMAIN_ID"] != "7", "test domain only"
S.external_launches = lambda own: []
S.nuc.start_controller = lambda: None   # never reach the real NUC from a test
LIVE = {"running": False}
type(S.inference).running = property(lambda self: LIVE["running"])   # a live policy launch, without starting one
S.inference.preview = False
results = []
def check(name, ok, info=""):
    results.append(ok); print(("PASS " if ok else "FAIL ") + name + (f"  ({info})" if info else ""))
torque_log = lambda: [l for l in json.load(open(OUT + "/mock_state.json"))["log"] if l.startswith("torque")]
def wait(cond, seconds):
    end = time.time() + seconds
    while time.time() < end:
        if cond(): return True
        time.sleep(0.1)
    return False
def after_move(extra):
    wait(lambda: not S.monitor.moving, 30); time.sleep(extra)
def near_open(cmd):
    pose = S.hand_open_pose()
    return cmd is not None and len(cmd) == 17 and max(abs(a - b) for a, b in zip(cmd, pose)) < 1e-3

def run():
    try:
        time.sleep(8)
        check("open pose read from the inference config", S.hand_open_pose() is not None and len(S.hand_open_pose()) == 17)

        # 1. no policy launch: the hand opens during the move and relaxes afterwards, as before
        S.monitor.tele["hand_cmd"] = None
        n = len(torque_log())
        note = S.operate.move2center()
        check("note says the hand opens", note.endswith("The hand opens."), note)
        check("open pose sent while moving", wait(lambda: near_open(S.monitor.tele.get("hand_cmd")), 2.0), str(S.monitor.tele.get("hand_cmd"))[:60])
        check("torque switched on", wait(lambda: "torque=True" in torque_log()[n:], 2.0), torque_log()[n:])   # the mock writes its log every few 0.1 s
        check("no hold without a policy launch", S.operate.hand_open_until is None)
        after_move(4.0)
        check("relaxed after the move", torque_log()[-1:] == ["torque=False"], torque_log()[n:])

        # 2. live policy launch: held open after the move
        LIVE["running"] = True
        n = len(torque_log())
        note = S.operate.move2center()
        check("note says it stays open", "stays open until Start policy" in note, note)
        check("hold set", S.operate.hand_open_until is not None)
        after_move(4.0)
        check("still powered 4 s after the move", "torque=False" not in torque_log()[n:], torque_log()[n:])
        sent = list(S.monitor._hand_times)
        time.sleep(1.0)
        check("stops sending after the move", not S.monitor.hand_following and S.monitor._hand_times[-1:] == sent[-1:], f"{len(sent)} recent")

        # 3. Start policy takes over: hold ends, no relax
        S.inference.policy_on = True
        time.sleep(1.0)
        check("hold ends when the policy runs", S.operate.hand_open_until is None)
        check("not relaxed while the policy runs", "torque=False" not in torque_log()[n:], torque_log()[n:])
        S.inference.policy_on = False

        # 4. nobody starts the policy: relaxed when the hold expires
        n = len(torque_log())
        S.operate.move2center(); after_move(0.5)
        S.operate.hand_open_until = time.time() - 0.1
        check("relaxed when the hold expires", wait(lambda: "torque=False" in torque_log()[n:], 3.0), torque_log()[n:])
        check("hold cleared", S.operate.hand_open_until is None)

        # 5. launch stopped during the hold: relaxed
        n = len(torque_log())
        S.operate.move2center(); after_move(0.5)
        LIVE["running"] = False
        check("relaxed when the launch stops", wait(lambda: "torque=False" in torque_log()[n:], 3.0), torque_log()[n:])

        # 6. no pose configured: the move works as before, no hand command
        S.INFERENCE_CFG = S.Path(OUT) / "no_pose.yaml"; S.INFERENCE_CFG.write_text("hand_qpos_dim: 17\n")
        LIVE["running"] = True
        S.monitor.tele["hand_cmd"] = None
        note = S.operate.move2center()
        check("no pose: note unchanged", "hand" not in note, note)
        time.sleep(1.0)
        check("no pose: no hand command", S.monitor.tele.get("hand_cmd") is None)
        check("no pose: no hold", S.operate.hand_open_until is None)
        after_move(0.5)
        print(f"{sum(results)} of {len(results)} passed")
        open(OUT + "/result", "w").write("ok" if all(results) else "fail")
    except Exception:
        import traceback; traceback.print_exc()
        open(OUT + "/result", "w").write("error")
    os._exit(0)
threading.Thread(target=run, daemon=True).start(); S.main()
