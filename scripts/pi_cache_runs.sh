#!/bin/bash
# Step 2 + Experiment A on the Pi: 4 tasks x (no cache, prompt cache), F16, -fa off, -t 2 -tb 4.
# Detached from the terminal:  nohup setsid bash scripts/pi_cache_runs.sh > results/pi_cache_runs.log 2>&1 < /dev/null &
# Safe to restart: finished runs (with sessions.jsonl) are skipped.

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
B="$REPO/third_party/gorilla/berkeley-function-call-leaderboard"
[ -d "$B" ] || { echo "BFCL not found at $B"; exit 1; }

SERVER="$HOME/llama.cpp/build-baseline/bin/llama-server -m $HOME/models/qwen3-1.7b-f16.gguf -c 16384 -t 2 -tb 4 -fa off --jinja -np 1 --port 8080 --cache-ram 0"
TASKS="${TASKS:-100 104 132 143}"
LOG=""
cleanup() { [ -n "$LOG" ] && kill $LOG 2>/dev/null; pkill -f llama-server; }
trap cleanup EXIT

run() {   # $1 = task id, $2 = run name, $3 = extra harness flags
  if [ -f results/$2/sessions.jsonl ]; then echo "$(date +%T) skip $2 (already done)"; return; fi
  echo "$(date +%T) start $2"
  pkill -f llama-server; sleep 3
  until [ "$(vcgencmd measure_temp | grep -o '[0-9]*' | head -1)" -lt 60 ]; do sleep 30; done
  $SERVER > results/server_$2.log 2>&1 &
  until curl -s localhost:8080/health | grep -q ok; do sleep 5; done
  ( while true; do echo "$(date +%T) $(vcgencmd measure_temp) $(vcgencmd measure_clock arm) $(vcgencmd get_throttled) fan=$(cat /sys/class/thermal/cooling_device0/cur_state)"; sleep 5; done ) > results/health_$2.log &
  LOG=$!
  python3 -m harness.run --bfcl-root "$B" --ids multi_turn_long_context_$1 $3 --out results/$2
  kill $LOG; LOG=""; pkill -f llama-server
  mv results/health_$2.log results/server_$2.log results/$2/
  echo "$(date +%T) done $2"
}

for T in $TASKS; do
  run $T pi_f16_fa0_t2_think_${T}_cap500 ""
  run $T pi_f16_fa0_t2_cache_think_${T}_cap500 "--cache-prompt"
done
echo "$(date +%T) ALL DONE"
