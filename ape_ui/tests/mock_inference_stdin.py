"""Stand-in for the policy launch when testing APE's evaluation of policy runs on a machine without ROS (tests/test_eval.py).
It takes the inference node's commands on its terminal instead of the ROS topic and prints the node's log lines."""
import sys, time
say = lambda level, text: print(f"[model_inference_node.py-1] [{level}] [{time.time():.3f}] [policy_publisher]: {text}", flush=True)
args = dict(a.split(":=", 1) for a in sys.argv[1:] if ":=" in a)
# colour switch: "start red" / "start blue" / "start yellow" run the policy loaded for that colour
spec = {c: args[f"{c}_policy_ckpt_path"] for c in ("red", "blue", "yellow") if args.get(f"{c}_policy_ckpt_path")}
print("About to load policy", flush=True)
on = False
for line in sys.stdin:
    c = line.strip().lower()
    which = c[6:] if c.startswith("start ") else ""
    if (c == "start" or which in ("red", "blue", "yellow")) and not on:
        if which and which not in spec:
            say("WARN", f"Not started: no {which!r} policy is loaded (launch with {which}_policy_ckpt_path)."); continue
        on = True; say("INFO", "Started new log file: inference_logs/mock-run/mock.hdf5")
        say("INFO", f"Policy started. Running the {which or 'main'} policy: {spec[which] if which else args.get('policy_ckpt_path')}" if spec else "Policy started.")
    elif c == "stop" and on:
        on = False; say("INFO", "Policy stopped.")
