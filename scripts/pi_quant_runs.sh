#!/bin/bash
# Lineage steps 3-4 on the Pi: weight quantization and KV-cache quantization, on top of the last
# kept configuration (tuned threads -t 2 -tb 4, flash attention off, prompt caching on).
# Same tasks, harness flags and run layout as scripts/pi_cache_runs.sh, so the rows compare 1:1
# with results/pi_f16_fa0_t2_cache_think_<task>_cap500.
#
# Detached from the terminal:
#   nohup setsid bash scripts/pi_quant_runs.sh > results/pi_quant_runs.log 2>&1 < /dev/null &
# Safe to restart: finished runs (with sessions.jsonl) are skipped. Progress: tail results/pi_quant_runs.log
# Compare afterwards:  python3 scripts/compare_sessions.py results/pi_*_cache_think_*_cap500
#
# RUNS is the queue, run in order, all TASKS for one configuration before the next one, so a
# configuration that finishes is complete for all 4 tasks. Each entry is
#   weights:K:V[:ctx[:fa]] weights = file suffix of ~/models/qwen3-1.7b-<weights>.gguf (or a full path)
#                          K, V    = KV-cache types (f16, q8_0, q4_0, ...); ctx default 16384;
#                          a 5th field "fa" turns flash attention on for that entry
# Default queue (priority order):
#   1. q4_k_m:f16:f16       step 3, weights only
#   2. q8_0:f16:f16         step 3, weights only
#   3. q4_0:f16:f16         step 3, weights only
#   4. q4_k_m:q8_0:f16      step 4, K cache in Q8_0. Works with flash attention off
#   5. q4_k_m:q8_0:q8_0     step 4, K and V in Q8_0. llama.cpp needs flash attention for a quantized
#                           V cache, so this run uses -fa on
#   6. q4_k_m:f16:f16 +FA   control: same as 1 with -fa on, separates the flash-attention cost from
#                           the V-cache quantization in 5 (Goat8's llama-bench: -fa on cuts decode at
#                           depth 4096 from ~6.5 to ~2.5 tokens/s)
# Pick the weights under the KV runs after the first three finish, e.g.
#   RUNS="q4_0:q8_0:f16 q4_0:q8_0:q8_0" bash scripts/pi_quant_runs.sh
# Optional 32k context (task 104 overflowed 16k; with 4-bit weights a 32k f16 cache fits):
#   RUNS="q4_k_m:f16:f16:32768" TASKS=104 bash scripts/pi_quant_runs.sh
#
# Other knobs: TASKS ("100 104 132 143"), THREADS ("-t 2 -tb 4"), FA (force on|off for every run),
# BIN, MODELS_DIR, COOL_C (wait until the CPU is below this before each run, default 60),
# START_TIMEOUT (s, default 900), FAN_FULL=1 (force the fan to full speed for the batch, restored at
# exit; the FP16 cache runs throttled at ~83 C), HARNESS (default "python3 -m harness.run").

REPO="$(cd "$(dirname "$0")/.." && pwd)"
cd "$REPO" || exit 1
B="$REPO/third_party/gorilla/berkeley-function-call-leaderboard"
[ -d "$B" ] || { echo "BFCL not found at $B"; exit 1; }

BIN="${BIN:-$HOME/llama.cpp/build-baseline/bin}"
MODELS_DIR="${MODELS_DIR:-$HOME/models}"
TASKS="${TASKS:-100 104 132 143}"
THREADS="${THREADS:--t 2 -tb 4}"
COOL_C="${COOL_C:-60}"
START_TIMEOUT="${START_TIMEOUT:-900}"
HARNESS="${HARNESS:-python3 -m harness.run}"
RUNS="${RUNS:-q4_k_m:f16:f16 q8_0:f16:f16 q4_0:f16:f16 q4_k_m:q8_0:f16 q4_k_m:q8_0:q8_0 q4_k_m:f16:f16:16384:fa}"
PORT=8080

LOG=""
cleanup() {
  [ -n "$LOG" ] && kill $LOG 2>/dev/null
  pkill -f llama-server
  [ "${FAN_FULL:-0}" = 1 ] && sudo -n pinctrl FAN_PWM a0 2>/dev/null
}
trap cleanup EXIT
if [ "${FAN_FULL:-0}" = 1 ]; then
  sudo -n pinctrl FAN_PWM op dl 2>/dev/null && echo "fan forced to full speed" || echo "could not force the fan (run sudo -v first)"
fi

temp_c() { vcgencmd measure_temp | grep -o '[0-9]*' | head -1; }

declare -A SHA   # one checksum per model file per batch

run() {   # $1 task, $2 run name, $3 server args (after -m), $4 model path
  local T=$1 NAME=$2 ARGS=$3 MODEL=$4
  if [ -f results/$NAME/sessions.jsonl ]; then echo "$(date +%T) skip $NAME (already done)"; return; fi
  echo "$(date +%T) start $NAME"
  pkill -f llama-server; sleep 3
  until [ "$(temp_c)" -lt "$COOL_C" ]; do sleep 30; done

  "$BIN/llama-server" -m "$MODEL" $ARGS > results/server_$NAME.log 2>&1 &
  local SPID=$! waited=0
  until curl -s localhost:$PORT/health | grep -q ok; do
    if ! kill -0 $SPID 2>/dev/null || [ $waited -ge "$START_TIMEOUT" ]; then
      echo "$(date +%T) FAILED to start llama-server for $NAME (see results/failed_$NAME/)"
      mkdir -p results/failed_$NAME && mv results/server_$NAME.log results/failed_$NAME/
      pkill -f llama-server; return
    fi
    sleep 5; waited=$((waited + 5))
  done

  ( while true; do echo "$(date +%T) $(vcgencmd measure_temp) $(vcgencmd measure_clock arm) $(vcgencmd get_throttled) fan=$(cat /sys/class/thermal/cooling_device0/cur_state 2>/dev/null)"; sleep 5; done ) > results/health_$NAME.log &
  LOG=$!
  $HARNESS --bfcl-root "$B" --ids multi_turn_long_context_$T --cache-prompt --out results/$NAME
  kill $LOG; LOG=""; pkill -f llama-server
  mkdir -p results/$NAME
  mv results/health_$NAME.log results/server_$NAME.log results/$NAME/
  # the harness metadata does not record threads, KV types or flash attention: keep the exact command
  { echo "$BIN/llama-server -m $MODEL $ARGS"
    echo "sha256 ${SHA[$MODEL]}"
    echo "llama.cpp $("$BIN/llama-server" --version 2>&1 | grep -m1 version)"; } > results/$NAME/server_cmd.txt
  echo "$(date +%T) done $NAME"
}

for R in $RUNS; do
  IFS=: read -r W K V CTX EXTRA <<< "$R"
  CTX=${CTX:-16384}
  case "$W" in /*) MODEL=$W; W=$(basename "$W" .gguf); W=${W#qwen3-1.7b-} ;; *) MODEL=$MODELS_DIR/qwen3-1.7b-$W.gguf ;; esac
  if [ ! -f "$MODEL" ]; then echo "$(date +%T) missing $MODEL, skipping $R"; continue; fi
  [ -n "${SHA[$MODEL]}" ] || SHA[$MODEL]=$(sha256sum "$MODEL" | cut -d' ' -f1)

  # flash attention: off as in the kept configuration, on when V is quantized (llama.cpp requires it)
  # or when the entry asks for it (":fa"); FA=on|off overrides everything
  FAV=off; { [ "$V" != f16 ] || [ "$EXTRA" = fa ]; } && FAV=on
  [ -n "${FA:-}" ] && FAV=$FA
  FAN=$([ "$FAV" = on ] && echo 1 || echo 0)

  KVTAG=""; [ "$K" != f16 ] || [ "$V" != f16 ] && KVTAG="_k${K}v${V}"
  CTXTAG=""; [ "$CTX" != 16384 ] && CTXTAG="_c$((CTX / 1024))k"
  ARGS="-c $CTX $THREADS -fa $FAV -ctk $K -ctv $V --jinja -np 1 --port $PORT --cache-ram 0"
  for T in $TASKS; do
    run "$T" "pi_${W}${KVTAG}${CTXTAG}_fa${FAN}_t2_cache_think_${T}_cap500" "$ARGS" "$MODEL"
  done
done
echo "$(date +%T) ALL DONE"
