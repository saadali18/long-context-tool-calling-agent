#!/usr/bin/env bash
# pi_bench_pruned.sh - Task 6: decode and prefill speed of the pruned 4B files on the Pi, next to the
# unpruned 4B Q4_K_M + traces imatrix. Same build and threads as the final config (-t 2 decode, 4 prefill),
# flash attention off, at an empty cache and at 4k tokens of context.
#
#   bash scripts/pi_bench_pruned.sh                 # every ~/models/qwen3-4b-prune*-q4_k_m.gguf
#   LEVELS="4 6" bash scripts/pi_bench_pruned.sh
#
# Writes results/bench_4b_prune<N>_{tg,pp}.txt. Start it detached so SSH drops do not kill it:
#   nohup bash scripts/pi_bench_pruned.sh > results/bench_pruned.log 2>&1 < /dev/null & disown
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
BENCH=${BENCH:-$HOME/llama.cpp/build-baseline/bin/llama-bench}
MODELS=${MODELS:-$HOME/models}
BASE=${BASE:-$MODELS/qwen3-4b-q4_k_m-traces.gguf}
LEVELS=${LEVELS:-$(ls "$MODELS"/qwen3-4b-prune*-q4_k_m.gguf 2>/dev/null | sed -E 's/.*prune([0-9]+)-.*/\1/' | sort -n | tr '\n' ' ')}
OUT=$REPO/results

cool() {   # wait until the SoC is below 60 C, so every file starts from the same temperature
  while (( $(vcgencmd measure_temp | tr -dc '0-9' | cut -c1-2) >= 60 )); do sleep 10; done
}

bench() {  # bench <model> <tag>
  echo "[$(date +%T)] $2"
  cool
  "$BENCH" -m "$1" -t 2 -fa 0 -p 0 -n 128 -d 0,4096 -r 3 -o md > "$OUT/bench_4b_$2_tg.txt"
  cool
  "$BENCH" -m "$1" -t 4 -fa 0 -p 512 -n 0 -r 3 -o md > "$OUT/bench_4b_$2_pp.txt"
  tail -n +3 "$OUT/bench_4b_$2_tg.txt" "$OUT/bench_4b_$2_pp.txt"
}

[[ -x "$BENCH" ]] || { echo "llama-bench not found at $BENCH" >&2; exit 1; }
[[ -f "$BASE" ]] && bench "$BASE" q4km_traces_ref || echo "baseline $BASE not found, skipping it"
for n in $LEVELS; do
  f=$MODELS/qwen3-4b-prune$n-q4_k_m.gguf
  [[ -f "$f" ]] || { echo "missing $f"; continue; }
  sha256sum "$f"
  bench "$f" "prune$n"
done
echo "[$(date +%T)] done; vcgencmd get_throttled: $(vcgencmd get_throttled)"
