#!/usr/bin/env bash
# pi_quant_bench.sh - Pi side of Task 5: speed, memory and power of each quantized GGUF and KV-cache type.
# Accuracy comes from the Kaggle run (identical GGUF files and llama.cpp commit, as the spec allows);
# latency, memory and power must be measured here.
#
# For every MODEL x KV pair it records, in $OUT/<model>__kv-<k>-<v>/:
#   memory.txt         llama-server peak RSS (VmHWM) and llama.cpp buffer sizes at -c $CTX
#   speed.md           llama-bench prefill (pp64) and decode (tg16) at depths $DEPTHS
#   thermal_power.csv  temperature, throttling and PMIC power every 5 s
#   metadata.txt       commit, build flags, sha256, settings, throttling at start and end
#
# Run (survives SSH drops), after copying the GGUFs from the Kaggle output to ~/models/:
#   MODELS="$HOME/models/qwen3-1.7b-q8_0-none.gguf $HOME/models/qwen3-1.7b-q4_k_m-traces.gguf" \
#     nohup bash quant/pi_quant_bench.sh > results/pi_quant_bench.log 2>&1 &
#   KVS="f16-f16 q8_0-q8_0 q8_0-q4_0" MODELS=$HOME/models/qwen3-1.7b-q4_k_m-traces.gguf bash quant/pi_quant_bench.sh
#
# A Q4 decode at depth 8192 takes a few minutes; a whole model with 3 depths is about 20 to 40 min
# (F16 about 2 h). Before starting: desktop off, `vcgencmd get_throttled` = 0x0, fan forced on
# (`sudo pinctrl FAN_PWM op dl`), nothing else running (`pgrep -af llama`).

set -uo pipefail

MODELS=${MODELS:?set MODELS to one or more GGUF paths}
KVS=${KVS:-f16-f16}
BIN=${BIN:-$HOME/llama.cpp/build-baseline/bin}
THREADS=${THREADS:-4}
CTX=${CTX:-16384}
DEPTHS=${DEPTHS:-0,2048,8192}
FA=${FA:-1}
OUT=${OUT:-$PWD/results/pi_quant_$(date +%Y%m%d_%H%M)}
mkdir -p "$OUT"

power_loop() {
  echo "time,temp_c,throttled,pmic_power_w" > "$1/thermal_power.csv"
  while true; do
    t=$(vcgencmd measure_temp | grep -oE '[0-9]+\.[0-9]+')
    th=$(vcgencmd get_throttled | cut -d= -f2)
    p=$(vcgencmd pmic_read_adc | awk '
      /current/ { n=substr($1,1,length($1)-2); split($2,b,"="); I[n]=b[2]+0 }
      /volt/    { n=substr($1,1,length($1)-2); split($2,b,"="); V[n]=b[2]+0 }
      END { s=0; for (k in I) if (k in V) s+=I[k]*V[k]; printf "%.3f", s }')
    echo "$(date +%T),$t,$th,$p" >> "$1/thermal_power.csv"
    sleep 5
  done
}

for MODEL in $MODELS; do
  [[ -f "$MODEL" ]] || { echo "missing $MODEL" >&2; continue; }
  for KV in $KVS; do
    K=${KV%-*}; V=${KV#*-}
    D="$OUT/$(basename "$MODEL" .gguf)__kv-$K-$V"
    mkdir -p "$D"
    echo "[$(date +%T)] $(basename "$MODEL") K=$K V=$V -> $D"
    {
      echo "date:        $(date -Is)"
      echo "model:       $MODEL"
      sha256sum "$MODEL"
      echo "llama.cpp:   $(git -C "$HOME/llama.cpp" rev-parse HEAD 2>/dev/null)"
      "$BIN/llama-server" --version 2>&1 | head -2
      grep -E "^(GGML_NATIVE|CMAKE_BUILD_TYPE)" "$BIN/../CMakeCache.txt"
      echo "threads=$THREADS ctx=$CTX depths=$DEPTHS fa=$FA cache_type_k=$K cache_type_v=$V"
      echo "throttled at start: $(vcgencmd get_throttled)"
    } > "$D/metadata.txt" 2>&1

    power_loop "$D" &
    LOGPID=$!
    vmstat -t 5 > "$D/vmstat.log" 2>&1 &
    VMPID=$!

    # memory: server loaded with the full context reserved, as the harness runs it
    sync; echo 3 | sudo -n tee /proc/sys/vm/drop_caches > /dev/null 2>&1 || true
    t0=$(date +%s.%N)
    "$BIN/llama-server" -m "$MODEL" -c "$CTX" -t "$THREADS" --jinja -np 1 --port 8089 \
      -fa on -ctk "$K" -ctv "$V" > "$D/server.log" 2>&1 &
    SPID=$!
    for _ in $(seq 1 600); do grep -qi "listening" "$D/server.log" && break; sleep 1; done
    t1=$(date +%s.%N)
    {
      echo "cold load to listening (page cache dropped if sudo -n works): $(awk "BEGIN { printf \"%.1f\", $t1 - $t0 }") s"
      grep -E "VmRSS|VmHWM" "/proc/$SPID/status"
      echo; free -m
      echo; grep -iE "KV|buffer size|model size|mapped|compute|repack" "$D/server.log"
    } > "$D/memory.txt" 2>&1
    kill "$SPID"; wait "$SPID" 2>/dev/null

    # throughput at several depths (decode reads all weights and the whole cache per token)
    /usr/bin/time -v -o "$D/bench_time.txt" "$BIN/llama-bench" -m "$MODEL" -t "$THREADS" -p 64 -n 16 \
      -d "$DEPTHS" -r 1 -fa "$FA" -ctk "$K" -ctv "$V" -o md 2>&1 | tee "$D/speed.md"

    echo "throttled at end: $(vcgencmd get_throttled)" >> "$D/metadata.txt"
    kill $LOGPID $VMPID 2>/dev/null
  done
done
echo "[$(date +%T)] done -> $OUT"
