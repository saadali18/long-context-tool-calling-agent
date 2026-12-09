#!/bin/bash
# Overnight Dec 6: (1) generic vs native build, (2) Q4_K_M at 32k context on tasks 104 and 132.
cd "$(dirname "$0")/.." || exit 1
cool() { until [ "$(vcgencmd measure_temp | grep -o '[0-9]*' | head -1)" -lt 60 ]; do sleep 30; done; }
echo "$(date +%T) start"

# 1. generic build (plain armv8-a, no A76-specific instructions), same commit
cd ~/llama.cpp
cmake -B build-generic -DGGML_NATIVE=OFF -DGGML_CPU_ARM_ARCH=armv8-a > /dev/null
cmake --build build-generic --target llama-bench -j4 > /dev/null 2>&1 || echo "generic build FAILED"
cd - > /dev/null
for b in baseline generic; do
  for m in f16 q4_k_m; do
    cool; ~/llama.cpp/build-$b/bin/llama-bench -m ~/models/qwen3-1.7b-$m.gguf -p 512 -n 64 -t 4 -fa 0 -r 2 \
      > results/bench_build_${b}_${m}.txt 2>&1
    echo "$(date +%T) bench $b $m done"
  done
done

# 2. Q4_K_M at 32k context, f16 cache, flash attention off, prompt caching
MODEL=qwen3-1.7b-q4_k_m TAG=q4_k_m_c32k CTX=32768 CACHE_ONLY=1 TASKS="104 132" bash scripts/pi_cache_quant_run.sh
echo "$(date +%T) ALL DONE"