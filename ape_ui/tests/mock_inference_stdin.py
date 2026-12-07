"""Stand-in for the policy launch when testing APE's evaluation of policy runs on a machine without ROS (tests/test_eval.py).
It takes the inference node's commands on its terminal instead of the ROS topic and prints the node's log lines."""
import sys, time
say = lambda level, text: print(f"[model_inference_node.py-1] [{level}] [{time.time():.3f}] [policy_publisher]: {text}", flush=True)
args = dict(a.split(":=", 1) for a in sys.argv[1:] if ":=" in a)
red = args.get("red_policy_ckpt_path", "")   # colour switch: "start red" runs this one
print("About to load policy", flush=True)
fails = int(args.get("grasp_fail_reset", "0") or 0)   # failed-grasp check: the node confirms it; "grasp_return" plays one move back
if fails:
    say("INFO", f"Grasp check: on. After {fails} failed grasps in a row the arm goes back to the start pose (thumb current from /right/hand/motor_current).")
on = False
for line in sys.stdin:
    c = line.strip().lower()
    if c in ("start", "start red") and not on:
        if c == "start red" and not red:
            say("WARN", "Not started: no 'red' policy is loaded (launch with red_policy_ckpt_path)."); continue
        on = True; say("INFO", "Started new log file: inference_logs/mock-run/mock.hdf5")
        say("INFO", f"Policy started. Running the {'red' if c == 'start red' else 'main'} policy: {red if c == 'start red' else args.get('policy_ckpt_path')}" if red else "Policy started.")
    elif c == "grasp_return" and on and fails:
        say("INFO", f"Grasp check: {fails} failed grasps in a row. Moving back to the start pose.")
        time.sleep(0.6); say("INFO", "Grasp check: back at the start pose after 0.6 s. The policy continues.")
    elif c == "stop" and on:
        on = False; say("INFO", "Policy stopped.")
