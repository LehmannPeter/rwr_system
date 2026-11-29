"""The Franka end-effector settings check and "Set standard values" (franka_config.py).

Part 1 needs nothing. Part 2 runs when MOCK_DIR is set: APE on port 8766 against tests/mock_station.py started
with MOCK_FRANKA=offset on a test ROS domain (never 7). Prints ALL PASSED at the end.
"""
import sys, os, threading, time, json, urllib.request, urllib.error
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import franka_config as F

def ok(cond, what):
    print(("ok   " if cond else "FAIL ") + what)
    if not cond: ok.failed = True
ok.failed = False

std = F.load_standard()
ok(std is not None and std["m_ee"] == 1.33 and std["f_t_ee"] == F.IDENTITY, "franka_standard.json loads")
EYE = list(F.IDENTITY)
good = {**{k: v for k, v in std.items()}, "f_t_ne": EYE, "ne_t_ee": EYE}
ok(F.check(good)["state"] == "ok", "standard values pass")
ok(F.check(None)["state"] == "unknown", "no robot state: unknown, not ok")
off = list(EYE); off[14] = 0.10339999943971634   # the robot state of 2026-11-28
bad = {**good, "f_t_ee": off, "f_t_ne": off}
c = F.check(bad)
ok(c["state"] == "bad" and c["can_set"] and not c["desk_only"] and "10.34" in c["differences"][0]["now"], "10.34 cm offset is found and can be set from APE")
t = F.tcp_frame(std, bad)
ok(abs(t[14] + 0.1034) < 1e-6 and all(abs(a - b) < 1e-9 for a, b in zip(t[:12], EYE[:12])), "tool frame cancels the offset: -10.34 cm")
# a rotated Desk frame (90 degrees about z, 5 cm along x): F_T_NE x NE_T_EE must be the identity
rot = [0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.05, 0.0, 0.0, 1.0]
t = F.tcp_frame(std, {**good, "f_t_ne": rot})
prod = F._vec(F._mul(F._mat(rot), F._mat(t)))
ok(all(abs(a - b) < 1e-9 for a, b in zip(prod, EYE)), "a rotated Desk frame is cancelled too")
c = F.check({**good, "m_ee": 0.73})
ok(c["state"] == "bad" and not c["can_set"] and c["desk_only"] == ["Hand mass (kg)"], "another hand mass: Desk only")
ok(F.check({**good, "m_ee": 1.33004})["state"] == "ok", "float noise is tolerated")

# what is kept for looking back: two csv columns per run, and the change log
ok(F.summary(bad) == {"ee_offset_cm": "0.00 / 0.00 / 10.34", "franka_standard": "NO"} and F.summary(good)["franka_standard"] == "yes"
   and F.summary(None) == {"ee_offset_cm": "", "franka_standard": ""}, "trials.csv columns: offset and standard yes/NO")
import tempfile, csv as _csv
with tempfile.TemporaryDirectory() as d:
    log = F.ChangeLog(os.path.join(d, "franka_config_log.csv"))
    wrote = [log.note(good), log.note(good), log.note(bad), log.note(bad), log.note(good)]
    again = F.ChangeLog(os.path.join(d, "franka_config_log.csv"))   # APE restarted
    wrote += [again.note(good), again.note({**good, "ne_t_ee": off})]
    rows = list(_csv.DictReader(open(os.path.join(d, "franka_config_log.csv"))))
    ok(wrote == [True, False, True, False, True, False, True] and len(rows) == 4, f"change log: a row only on a change, also across a restart ({wrote})")
    ok(rows[1]["standard"] == "NO" and rows[1]["f_t_ne_cm"] == "0.00 / 0.00 / 10.34" and "Flange" in rows[1]["differs_in"] and rows[0]["standard"] == "yes", "change log row shows what differs")
    ok(rows[3]["ne_t_ee_cm"] == "0.00 / 0.00 / 10.34" and rows[3]["standard"] == "yes", "a change made through the controller is logged too, even if the sum is standard")

if os.environ.get("MOCK_DIR"):
    OUT = os.environ["MOCK_DIR"]
    sys.argv = ["server.py", "--port", "8766"]
    import server as S
    S.external_launches = lambda own: []
    def api(path, post=True):
        req = urllib.request.Request("http://127.0.0.1:8766" + path, data=b"{}" if post else None, headers={"Content-Type": "application/json"})
        try: return json.load(urllib.request.urlopen(req, timeout=15))
        except urllib.error.HTTPError as e: return {"ERR": json.loads(e.read().decode()).get("detail", "")}
    fc = lambda: api("/api/status", False)["ros"]["franka_config"]
    log = lambda: json.load(open(OUT + "/mock_state.json"))["log"]
    def run():
        try:
            time.sleep(8)
            s = api("/api/status", False)
            ok("franka_config" in s["features"], "feature announced")
            c = fc()
            ok(c["state"] == "bad" and c["can_set"] and {d["field"] for d in c["differences"]} == {"f_t_ee", "m_load"}, f"offset and load reported: {[d['label'] + ' ' + d['now'] for d in c['differences']]}")
            r = api("/api/franka/standard")
            ok("black stop button" in r.get("ERR", "") and not any(x.startswith("set_") for x in log()), "refused while the controller holds the arm (mode ready)")
            open(OUT + "/mode", "w").write("5"); time.sleep(1.0)
            r = api("/api/franka/standard")
            ok(r.get("set") == ["set_tcp_frame", "set_load"], f"set while stopped: {r.get('set') or r}")
            time.sleep(0.5)
            ok(fc()["state"] == "ok", "afterwards the settings are the standard ones")
            ok("nothing" in api("/api/franka/standard").get("ERR", "").lower() or "standard" in api("/api/franka/standard").get("ERR", ""), "a second press changes nothing")
            ok([x for x in log() if x.startswith("set_")] == ["set_tcp_frame", "set_load"], "exactly two service calls")
            snap = S.monitor.controller_snapshot()
            ok(any(k.startswith("/paco/") for k in snap["nodes"]) and not snap["problems"], f"controller parameters read: {list(snap['nodes'])} {snap['problems']}")
            ok(snap["nodes"].get("/paco/mock_controller", {}).get("stiffness") == [600.0, 30.0], "parameter values are stored")
            json.dumps(snap)
            rows = list(_csv.DictReader(open(str(S.DATA / "franka_config_log.csv"))))
            ok(len(rows) >= 2 and rows[0]["standard"] == "NO" and rows[-1]["standard"] == "yes", f"APE wrote the change log: {[(r['time'][11:], r['standard'], r['f_t_ee_cm']) for r in rows]}")
            tid = S._eval_begin(dict(S._eval_meta(), run="Mock_run", ckpt="checkpoints/x.pth")); tr = S.evals.current; time.sleep(4)
            ok(tr["station"]["franka_config"]["state"] == "ok" and tr["station"]["controller"] and "/paco/mock_controller" in tr["station"]["controller"]["nodes"]
               and len(tr["station"]["end_effector_parameters"]["f_t_ne"]) == 16, "a run's record holds the settings check and the controller parameters")
            S.evals.cancel()
        except Exception:
            import traceback; traceback.print_exc(); ok.failed = True
        print("SOME FAILED" if ok.failed else "ALL PASSED", flush=True); os._exit(1 if ok.failed else 0)
    threading.Thread(target=run, daemon=True).start(); S.main()
else:
    print("SOME FAILED" if ok.failed else "ALL PASSED (part 1 only: set MOCK_DIR for the server part)")
