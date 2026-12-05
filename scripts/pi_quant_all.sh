#!/bin/bash
# Step 4: run all three quantized formats on the Pi, prompt caching only.
cd "$(dirname "$0")/.." || exit 1
for q in q4_0 q4_k_m q8_0; do
  MODEL=qwen3-1.7b-$q TAG=$q CACHE_ONLY=1 bash scripts/pi_cache_quant_run.sh
done
