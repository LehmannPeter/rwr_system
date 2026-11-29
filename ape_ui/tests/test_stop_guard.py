"""APE refuses to stop the recording launch while the logger is saving a demo (no ROS, no launch, no robot).

Run from ~/rwr_humble_ws:  ROS_DOMAIN_ID=181 APE_ROS_DOMAIN_ID=181 pixi run python ~/Projects/rwr_system/ape_ui/tests/test_stop_guard.py
"""
import os, sys, tempfile, time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.argv = ["server.py", "--port", "8766"]
import server as S
from fastapi.testclient import TestClient

raw = Path(tempfile.mkdtemp()) / "raw"
(raw / "syn_test").mkdir(parents=True)
S.RAW = raw   # never look at the station's real raw folder
stopped = []
S.recording.stop = lambda *a, **k: stopped.append(1)   # never send Ctrl-C to anything
S.teleop.stop = lambda *a, **k: None
client = TestClient(S.app)   # no `with`: the lifespan (ROS monitor, background jobs) does not start
fails = 0


def check(name, cond, extra=""):
    global fails
    fails += not cond
    print(("ok  " if cond else "FAIL"), name, extra)


def stop(body=None):
    n = len(stopped)
    r = client.post("/api/recording/stop", json=body or {})
    return r.status_code, len(stopped) > n, r.json().get("detail", "")


S.operate.rec = "idle"
code, did, _ = stop()
check("idle: stops", code == 200 and did, code)

S.operate.rec = "saving"
code, did, detail = stop()
check("APE saving: refused, nothing stopped", code == 409 and not did, detail)
code, did, _ = stop({"force": True})
check("APE saving + force: stops", code == 200 and did, code)

S.operate.rec = "idle"
part = raw / "syn_test" / "20261129_020000.h5.part"
part.write_bytes(b"x")
code, did, detail = stop()
check("fresh .h5.part (APE lost track): refused", code == 409 and not did and part.name in detail, detail)
old = time.time() - 3600
os.utime(part, (old, old))
code, did, _ = stop()
check("stale .h5.part (old failed save): stops", code == 200 and did, code)

r = client.post("/api/teleop/stop", json={})
check("teleop launch unaffected", r.status_code == 200, r.status_code)
r = client.post("/api/recording/stop")   # an old page sends no body
check("request without a body works", r.status_code == 200, r.status_code)

print("ALL PASSED" if not fails else f"{fails} FAILED")
os._exit(1 if fails else 0)
