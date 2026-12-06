#!/bin/bash
# Start the demo-day APE (branch demo-day, ~/Projects/rwr_system_demo) detached, on its own port (default 8766):
#   ~/Projects/rwr_system_demo/ape_ui/run_demo.sh [port]
# Only one APE should drive the station at a time. Both start the policy launch, the arm mover and the NUC session,
# and the normal APE's background encoding would run during the demo runs. Stop the normal APE (port 8765) first.
PORT="${1:-8766}"
HERE="$(dirname "$(readlink -f "$0")")"
if ss -ltn | grep -q "127.0.0.1:$PORT "; then
    echo "Port $PORT is in use (an APE test server or another APE?):"; ss -ltnp | grep ":$PORT " ; exit 1
fi
OTHERS=$(pgrep -af "ape_ui/server.py" | grep -v "$HERE/server.py")
if [ -n "$OTHERS" ]; then
    echo "Note: another APE is running. Stop it before using this one with the robot:"; echo "$OTHERS"
fi
mkdir -p "$HOME/rwr_humble_ws/logs"
LOG="$HOME/rwr_humble_ws/logs/ape_demo_$(date +%Y%m%d-%H%M%S).log"
setsid nohup "$HERE/run.sh" --port "$PORT" > "$LOG" 2>&1 < /dev/null &
for i in $(seq 1 60); do curl -s -o /dev/null "localhost:$PORT/api/status" && break; sleep 1; done
if curl -s -o /dev/null "localhost:$PORT/api/status"; then echo "Demo-day APE: http://localhost:$PORT  (log $LOG)"; else echo "Not up after 60 s, see $LOG"; exit 1; fi
