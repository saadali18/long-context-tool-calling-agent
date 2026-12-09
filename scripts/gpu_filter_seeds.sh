#!/bin/bash
# Task 7 accuracy on the GPU: the 18 test tasks x 3 seeds, FP16 + prompt caching,
# with the tool-output filter ON. Same model and settings as the earlier GPU seed runs
# (results/gpu_fp16_fa0_cache_think_18_tasks_seed0..2), so the only change is the filter.
#
#   LLAMA_SERVER=~/llama.cpp/build-cuda/bin/llama-server \
#   MODEL=~/models/qwen3-1.7b-f16.gguf  bash scripts/gpu_filter_seeds.sh
#
# Options: SEEDS="0 1 2"  TAG=fp16 (folder name)  NOFILTER=1 (control run, same script without the filter)
# Safe to restart: finished seeds (with bfcl_scores.json) are skipped.
cd "$(dirname "$0")/.." || exit 1
B="${BFCL_ROOT:-third_party/gorilla/berkeley-function-call-leaderboard}"
LLAMA_SERVER="${LLAMA_SERVER:-$HOME/llama.cpp/build-cuda/bin/llama-server}"
MODEL="${MODEL:-$HOME/models/qwen3-1.7b-f16.gguf}"
TAG="${TAG:-fp16}"
SEEDS="${SEEDS:-0 1 2}"
PORT="${PORT:-8081}"
[ -x "$LLAMA_SERVER" ] || { echo "llama-server not found: $LLAMA_SERVER"; exit 1; }
[ -f "$MODEL" ] || { echo "model not found: $MODEL"; exit 1; }
N=$(cd "$B" && python3 -c "from bfcl_eval.eval_checker.multi_turn_eval.func_source_code.long_context import MA_5_EXTENSION as m; print(len(m))")
[ "$N" = "500" ] || { echo "lists not capped (MA_5=$N): run  python3 scripts/cap_long_context.py  on $B first"; exit 1; }

FLT="--filter-outputs"; SFX="filt"
[ -n "$NOFILTER" ] && { FLT=""; SFX="nofilt"; }
for S in $SEEDS; do
  OUT="results/gpu_${TAG}_fa0_cache_think_18_tasks_${SFX}_seed$S"
  mkdir -p results
  [ -f "$OUT/bfcl_scores.json" ] && { echo "skip $OUT (done)"; continue; }
  echo "$(date +%T) start $OUT"
  python3 -m harness.run --bfcl-root "$B" --split splits/tasks_TradingBot_MessageAPI.json --which test \
    --extra-tasks data/long_tasks.jsonl --thinking on --temperature 0.6 --top-p 0.95 --top-k 20 --min-p 0 \
    --max-tokens 4096 --seed "$S" --cache-prompt $FLT --server-url "http://127.0.0.1:$PORT" \
    --launch-server "$LLAMA_SERVER -m $MODEL -c 16384 -ngl 99 -fa off --cache-ram 0 --jinja -np 1 --host 127.0.0.1 --port $PORT" \
    --out "$OUT" > "$OUT.log" 2>&1
  tail -1 "$OUT.log"
done
echo "$(date +%T) ALL DONE"
