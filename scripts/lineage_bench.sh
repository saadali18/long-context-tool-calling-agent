#!/usr/bin/env bash
# lineage_bench.sh - Task 3 items 1-3 measured for any configuration AFTER the baseline
# (other weight formats, model sizes, KV-cache types). Same method as baseline_bench.sh, which
# stays untouched so the Nov 6 BF16 baseline remains reproducible:
#   1. prefill + decode throughput at several context depths
#   2. memory breakdown (weights / KV cache / compute buffers / rest)
#   3. measured memory bandwidth (for the bandwidth-bound check)
# Logs temperature, throttling and PMIC power every 5 s for the whole run.
#
# Differences from baseline_bench.sh:
#   MODEL=...        required (no 1.7B BF16 default)
#   KV_TYPE=q8_0     KV-cache type for K and V (-ctk/-ctv), server and llama-bench
#   FA=1|0           flash attention (llama-bench -fa 1, server -fa on); needed for a quantized V cache
#   NP=1             server slots; default 1, as the harness runs (the baseline used llama-server's 4)
#   SKIP_MEM=1 SKIP_BW=1 SKIP_BENCH=1   skip a section (a fill test only needs the bench)
#   Also logs vmstat every 5 s (swap in/out, and disk reads: weights evicted and re-read from the
#   SD card show up as bi > 0 during decode) and llama-bench's peak RSS via /usr/bin/time.
#
# Run (survives SSH drops):
#   MODEL=~/models/qwen3-4b-q8_0.gguf nohup bash scripts/lineage_bench.sh > results/bench.log 2>&1 &
#
# Fill test for a 4B config (fills the KV cache to ~15k tokens and watches for paging):
#   MODEL=~/models/qwen3-4b-q8_0.gguf KV_TYPE=f16 FA=1 SKIP_MEM=1 SKIP_BW=1 \
#     DEPTHS=0,2048,8192,15360 OUT=$PWD/results/pi_4b_q8_0_fill_kvf16 bash scripts/lineage_bench.sh

set -uo pipefail

MODEL=${MODEL:?set MODEL=/path/to/model.gguf}
[[ -f "$MODEL" ]] || { echo "model not found: $MODEL" >&2; exit 1; }
BIN=${BIN:-$HOME/llama.cpp/build-baseline/bin}
THREADS=${THREADS:-4}
CTX=${CTX:-16384}
DEPTHS=${DEPTHS:-0,2048,8192}
OUT=${OUT:-$PWD/results/lineage_$(basename "$MODEL" .gguf)_$(date +%Y%m%d_%H%M)}
KV_TYPE=${KV_TYPE:-}
FA=${FA:-}
NP=${NP:-1}
SKIP_MEM=${SKIP_MEM:-0}
SKIP_BW=${SKIP_BW:-0}
SKIP_BENCH=${SKIP_BENCH:-0}

SERVER_EXTRA=(); BENCH_EXTRA=()
if [[ -n "$KV_TYPE" ]]; then
  SERVER_EXTRA+=(-ctk "$KV_TYPE" -ctv "$KV_TYPE"); BENCH_EXTRA+=(-ctk "$KV_TYPE" -ctv "$KV_TYPE")
fi
if [[ -n "$FA" ]]; then
  BENCH_EXTRA+=(-fa "$FA")
  if [[ "$FA" == 1 ]]; then SERVER_EXTRA+=(-fa on); else SERVER_EXTRA+=(-fa off); fi
fi
[[ -n "$NP" ]] && SERVER_EXTRA+=(-np "$NP")
mkdir -p "$OUT"
echo "Results -> $OUT"

# ---------- 0. metadata (reproducibility record) ----------
{
  echo "date:        $(date -Is)"
  echo "model:       $MODEL"
  sha256sum "$MODEL"
  echo "llama.cpp:   $(git -C "$HOME/llama.cpp" rev-parse HEAD 2>/dev/null)"
  "$BIN/llama-server" --version 2>&1 | head -4
  grep -E "^(GGML_NATIVE|CMAKE_BUILD_TYPE)" "$BIN/../CMakeCache.txt"
  echo "model bytes: $(stat -c %s "$MODEL")"
  echo "threads=$THREADS ctx=$CTX depths=$DEPTHS kv_type=${KV_TYPE:-default} fa=${FA:-default} np=${NP:-default}"
  echo "board:       $(tr -d '\0' < /proc/device-tree/model)"
  echo "kernel:      $(uname -r)"
  echo "boot target: $(systemctl get-default)"
  echo "--- config.txt (active lines) ---"
  grep -vE '^#|^$' /boot/firmware/config.txt
  echo "throttled at start: $(vcgencmd get_throttled)"
} > "$OUT/metadata.txt" 2>&1

# ---------- background logger: temp, throttling, power ----------
log_loop() {
  echo "time,temp_c,throttled,pmic_power_w" > "$OUT/thermal_power.csv"
  while true; do
    t=$(vcgencmd measure_temp | grep -oE '[0-9]+\.[0-9]+')
    th=$(vcgencmd get_throttled | cut -d= -f2)
    # sum V*I over the PMIC rails (rail_A current x rail_V voltage)
    p=$(vcgencmd pmic_read_adc | awk '
      /current/ { n=substr($1,1,length($1)-2); split($2,b,"="); I[n]=b[2]+0 }
      /volt/    { n=substr($1,1,length($1)-2); split($2,b,"="); V[n]=b[2]+0 }
      END { s=0; for (k in I) if (k in V) s+=I[k]*V[k]; printf "%.3f", s }')
    echo "$(date +%T),$t,$th,$p" >> "$OUT/thermal_power.csv"
    sleep 5
  done
}
log_loop &
LOGPID=$!
vmstat -t 5 > "$OUT/vmstat.log" 2>&1 &
VMPID=$!
trap 'kill $LOGPID $VMPID 2>/dev/null' EXIT

# ---------- 2. memory breakdown (quick, ~2 min) ----------
if [[ "$SKIP_MEM" != 1 ]]; then
echo "[$(date +%T)] memory breakdown..."
free -m > "$OUT/memory_idle.txt"
"$BIN/llama-server" -m "$MODEL" -c "$CTX" -t "$THREADS" --jinja --port 8080 "${SERVER_EXTRA[@]}" \
  > "$OUT/server.log" 2>&1 &
SPID=$!
for _ in $(seq 1 300); do
  grep -qi "listening" "$OUT/server.log" && break
  sleep 1
done
{
  echo "=== process memory (VmRSS = now, VmHWM = peak) ==="
  grep -E "VmRSS|VmHWM" "/proc/$SPID/status"
  echo; echo "=== system memory with server loaded ==="
  free -m
  echo; echo "=== llama.cpp allocations from server log ==="
  grep -iE "KV|buffer size|model size|mapped|compute" "$OUT/server.log"
} > "$OUT/memory.txt" 2>&1
kill "$SPID"; wait "$SPID" 2>/dev/null
fi

# ---------- 3. memory bandwidth (quick, ~1 min) ----------
if [[ "$SKIP_BW" != 1 ]]; then
echo "[$(date +%T)] memory bandwidth..."
if command -v sysbench >/dev/null; then
  for th in 1 4; do
    echo "=== read, $th thread(s) ===" >> "$OUT/bandwidth.txt"
    sysbench memory --memory-block-size=512M --memory-total-size=40G \
      --memory-oper=read --threads=$th run >> "$OUT/bandwidth.txt" 2>&1
  done
else
  echo "sysbench not installed (sudo apt install -y sysbench)" > "$OUT/bandwidth.txt"
fi
fi

# ---------- 1. throughput at several depths (long: hours) ----------
if [[ "$SKIP_BENCH" != 1 ]]; then
echo "[$(date +%T)] throughput at depths $DEPTHS ..."
# peak RSS of llama-bench (its context = depth + 64 + 16 tokens, so the deepest test is the peak)
TIMEV=(); [[ -x /usr/bin/time ]] && TIMEV=(/usr/bin/time -v -o "$OUT/bench_time.txt")
if "$BIN/llama-bench" --help 2>&1 | grep -q -- "n-depth"; then
  "${TIMEV[@]}" "$BIN/llama-bench" -m "$MODEL" -t "$THREADS" -p 64 -n 16 -d "$DEPTHS" -r 1 -o md \
    "${BENCH_EXTRA[@]}" 2>&1 | tee "$OUT/speed.md"
else
  echo "(llama-bench has no -d; falling back to prompt lengths, decode at depth 0 only)" \
    | tee "$OUT/speed.md"
  "${TIMEV[@]}" "$BIN/llama-bench" -m "$MODEL" -t "$THREADS" -p "64,${DEPTHS#0,}" -n 16 -r 1 -o md \
    "${BENCH_EXTRA[@]}" 2>&1 | tee -a "$OUT/speed.md"
fi
fi

echo "throttled at end: $(vcgencmd get_throttled)" >> "$OUT/metadata.txt"
echo "[$(date +%T)] done -> $OUT"
