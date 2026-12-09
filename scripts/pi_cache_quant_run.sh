#!/bin/bash
# Pi agent sessions with the tuned server (-fa off, -t 2 -tb 4, --cache-ram 0).
# Defaults reproduce steps 2-3 (FP16, with and without prompt caching).
# Options (environment variables):
#   MODEL=qwen3-1.7b-q4_0   model file name in ~/models, without .gguf   (default qwen3-1.7b-f16)
#   TAG=q4_0                short name used in folder names               (default f16)
#   CACHE_ONLY=1            run only the prompt-caching sessions
#   TASKS="100 104"         task ids                                       (default 100 104 132 143)
#   FILTER=1                Task 7: add --filter-outputs; folder names get _filt
#   FINAL=1                 all 18 test tasks (13 BFCL + our long tasks a1_long_context_1-4, 6)
#                           A task id can be a BFCL number (100) or one of ours (a1_long_context_2).
# Detached:  nohup bash scripts/pi_cache_runs.sh > results/<name>.log 2>&1 < /dev/null & disown
# Safe to restart: finished runs (with sessions.jsonl) are skipped.

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
B="$REPO/third_party/gorilla/berkeley-function-call-leaderboard"
[ -d "$B" ] || { echo "BFCL not found at $B"; exit 1; }

MODEL="${MODEL:-qwen3-1.7b-f16}"
TAG="${TAG:-f16}"
TASKS="${TASKS:-100 104 132 143}"
[ -n "$FINAL" ] && TASKS="100 104 107 116 118 120 127 131 132 138 143 145 146 a1_long_context_1 a1_long_context_2 a1_long_context_3 a1_long_context_4 a1_long_context_6"
CTX="${CTX:-16384}"
# in the SERVER= line, replace  -c CTX  with:

[ -f "$HOME/models/$MODEL.gguf" ] || { echo "model not found: $HOME/models/$MODEL.gguf"; exit 1; }

SERVER="$HOME/llama.cpp/build-baseline/bin/llama-server -m $HOME/models/$MODEL.gguf -c $CTX -t 2 -tb 4 -fa off --jinja -np 1 --port 8080 --cache-ram 0"
LOG=""
cleanup() { [ -n "$LOG" ] && kill $LOG 2>/dev/null; pkill -f llama-server; }
trap cleanup EXIT

run() {   # $1 = task id, $2 = run name, $3 = extra harness flags
  if [ -f results/$2/sessions.jsonl ]; then echo "$(date +%T) skip $2 (already done)"; return; fi
  echo "$(date +%T) start $2  model=$MODEL"
  pkill -f llama-server; sleep 3
  until [ "$(vcgencmd measure_temp | grep -o '[0-9]*' | head -1)" -lt 60 ]; do sleep 30; done
  $SERVER > results/server_$2.log 2>&1 &
  until curl -s localhost:8080/health | grep -q ok; do sleep 5; done
  ( while true; do echo "$(date +%T) $(vcgencmd measure_temp) $(vcgencmd measure_clock arm) $(vcgencmd get_throttled) fan=$(cat /sys/class/thermal/cooling_device0/cur_state)"; sleep 5; done ) > results/health_$2.log &
  LOG=$!
  ID=$1; case $ID in a1_*) ;; *) ID=multi_turn_long_context_$ID ;; esac
  python3 -m harness.run --bfcl-root "$B" --extra-tasks data/long_tasks.jsonl --ids $ID $3 --out results/$2
  kill $LOG; LOG=""; pkill -f llama-server
  mv results/health_$2.log results/server_$2.log results/$2/
  echo "$(date +%T) done $2"
}

FLT=""; SFX=""
[ -n "$FILTER" ] && { FLT="--filter-outputs"; SFX="_filt"; }
for T in $TASKS; do
  [ -z "$CACHE_ONLY" ] && run $T pi_${TAG}_fa0_t2_think_${T}_cap500${SFX} "$FLT"
  run $T pi_${TAG}_fa0_t2_cache_think_${T}_cap500${SFX} "--cache-prompt $FLT"
done
echo "$(date +%T) ALL DONE ($TAG)"
