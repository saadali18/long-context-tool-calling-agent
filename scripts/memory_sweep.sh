#!/usr/bin/env bash
# memory_sweep.sh - load llama-server once per (model x context x KV-cache type) on the Pi and
# record what it costs in RAM. llama.cpp reserves the whole KV cache at startup, so the peak
# after loading is close to the peak of a full session (1.7B BF16: 5,739 MiB at startup vs
# 5,807 MiB over the whole task 143 session).
#
#   MODELS="$HOME/models/qwen3-4b-q8_0.gguf $HOME/models/qwen3-4b-q4_k_m.gguf $HOME/models/qwen3-4b-q4_0.gguf" \
#     nohup bash scripts/memory_sweep.sh > results/memory_sweep.log 2>&1 &
#
# Knobs (env): MODELS, CTXS ("16384 32768"), KVS ("f16 q8_0"), THREADS (4), MLOCK (0|1),
#   DROP_CACHES (1: cold start each load; needs passwordless sudo), BIN, PORT, LOAD_TIMEOUT (s), OUT.
#
# Output: $OUT/memory_sweep.csv (one row per configuration), $OUT/<config>/ (server log,
#   /proc status, free -m, vmstat), $OUT/metadata.txt. Summarize with:
#   python3 scripts/summarize_memory.py $OUT
#
# A configuration that fails to start (OOM-killed, mlock refused, ...) is recorded with
# status=failed, not skipped: "does not fit" is a result.

set -uo pipefail

MODELS=${MODELS:-$HOME/models/qwen3-4b-q8_0.gguf $HOME/models/qwen3-4b-q4_k_m.gguf $HOME/models/qwen3-4b-q4_0.gguf}
CTXS=${CTXS:-16384 32768}
KVS=${KVS:-f16 q8_0}
THREADS=${THREADS:-4}
MLOCK=${MLOCK:-0}
DROP_CACHES=${DROP_CACHES:-1}
BIN=${BIN:-$HOME/llama.cpp/build-baseline/bin}
PORT=${PORT:-8090}
LOAD_TIMEOUT=${LOAD_TIMEOUT:-900}
SETTLE_S=${SETTLE_S:-5}
OUT=${OUT:-$PWD/results/memory_sweep_$(date +%Y%m%d_%H%M)}
mkdir -p "$OUT"
CSV="$OUT/memory_sweep.csv"
echo "Results -> $OUT"

meminfo_kb() { awk -v k="$1:" '$1==k {print $2}' /proc/meminfo; }
status_kb()  { awk -v k="$2:" '$1==k {print $2}' "/proc/$1/status" 2>/dev/null; }
vc()         { command -v vcgencmd >/dev/null && vcgencmd "$@" 2>/dev/null; }

drop_caches() {
  [[ "$DROP_CACHES" == 1 ]] || return 0
  sync
  if ! echo 3 | sudo -n tee /proc/sys/vm/drop_caches >/dev/null 2>&1; then
    echo "  (could not drop caches: run 'sudo -v' first or set DROP_CACHES=0)" >&2
    return 1
  fi
}

# ---------- metadata ----------
{
  echo "date:        $(date -Is)"
  echo "host:        $(hostname)"
  echo "board:       $(tr -d '\0' < /proc/device-tree/model 2>/dev/null)"
  echo "kernel:      $(uname -r)"
  echo "boot target: $(systemctl get-default 2>/dev/null)"
  echo "llama.cpp:   $(git -C "$BIN/../.." rev-parse HEAD 2>/dev/null)"
  "$BIN/llama-server" --version 2>&1 | head -2
  grep -E "^(GGML_NATIVE|CMAKE_BUILD_TYPE|GGML_CPU_KLEIDIAI|GGML_CPU_REPACK)" "$BIN/../CMakeCache.txt" 2>/dev/null
  echo "threads:     $THREADS"
  echo "ctxs:        $CTXS"
  echo "kv types:    $KVS"
  echo "mlock:       $MLOCK"
  echo "drop caches: $DROP_CACHES"
  echo "ulimit -l:   $(ulimit -l)"
  echo "MemTotal:    $(meminfo_kb MemTotal) kB"
  echo "SwapTotal:   $(meminfo_kb SwapTotal) kB"
  echo "throttled at start: $(vc get_throttled)"
  echo "--- models ---"
  for m in $MODELS; do
    echo "$(stat -c %s "$m" 2>/dev/null) bytes  $m"
    [[ "${SKIP_SHA:-0}" == 1 ]] || sha256sum "$m"
  done
} > "$OUT/metadata.txt" 2>&1

[[ -f "$CSV" ]] || echo "model,file_bytes,ctx,kv,mlock,status,cold,load_s,vmhwm_kb,vmrss_kb,rss_anon_kb,rss_file_kb,mem_total_kb,idle_avail_kb,loaded_avail_kb,swap_used_idle_kb,swap_used_loaded_kb,model_buf_mib,kv_buf_mib,compute_buf_mib,temp_c,throttled" > "$CSV"

for model in $MODELS; do
  if [[ ! -f "$model" ]]; then echo "missing model: $model" >&2; continue; fi
  mname=$(basename "$model" .gguf)
  fbytes=$(stat -c %s "$model")
  for ctx in $CTXS; do
    for kv in $KVS; do
      tag="${mname}_c${ctx}_kv${kv}$([[ "$MLOCK" == 1 ]] && echo _mlock)"
      d="$OUT/$tag"; mkdir -p "$d"
      echo "[$(date +%T)] $tag"

      # make sure nothing else holds memory
      if pgrep -x llama-server >/dev/null || pgrep -x llama-bench >/dev/null; then
        echo "  another llama-server/llama-bench is running; stop it first" >&2; exit 1
      fi

      cold=0; drop_caches && cold=1
      sleep 2
      free -m > "$d/free_idle.txt"
      idle_avail=$(meminfo_kb MemAvailable)
      swap_idle=$(( $(meminfo_kb SwapTotal) - $(meminfo_kb SwapFree) ))

      args=(-m "$model" -c "$ctx" -t "$THREADS" --jinja -np 1 -fa on -ctk "$kv" -ctv "$kv"
            --host 127.0.0.1 --port "$PORT" -lv 4)
      [[ "$MLOCK" == 1 ]] && args+=(--mlock)
      echo "${BIN}/llama-server ${args[*]}" > "$d/command.txt"

      vmstat -t 1 > "$d/vmstat.log" 2>&1 & VMPID=$!
      t0=$(date +%s.%N)
      "$BIN/llama-server" "${args[@]}" > "$d/server.log" 2>&1 & SPID=$!

      status=failed
      for _ in $(seq 1 "$LOAD_TIMEOUT"); do
        if grep -q "listening on" "$d/server.log"; then status=ok; break; fi
        kill -0 "$SPID" 2>/dev/null || break
        sleep 1
      done
      load_s=$(awk -v a="$t0" -v b="$(date +%s.%N)" 'BEGIN {printf "%.1f", b - a}')
      [[ "$status" == failed ]] && kill -0 "$SPID" 2>/dev/null && status=timeout

      vmhwm=""; vmrss=""; ranon=""; rfile=""; loaded_avail=""; swap_loaded=""
      if [[ "$status" == ok ]]; then
        sleep "$SETTLE_S"
        cp "/proc/$SPID/status" "$d/proc_status.txt" 2>/dev/null
        vmhwm=$(status_kb "$SPID" VmHWM); vmrss=$(status_kb "$SPID" VmRSS)
        ranon=$(status_kb "$SPID" RssAnon); rfile=$(status_kb "$SPID" RssFile)
        loaded_avail=$(meminfo_kb MemAvailable)
        swap_loaded=$(( $(meminfo_kb SwapTotal) - $(meminfo_kb SwapFree) ))
        free -m > "$d/free_loaded.txt"
      fi

      kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null
      kill "$VMPID" 2>/dev/null; wait "$VMPID" 2>/dev/null
      if [[ "$status" != ok ]]; then
        echo "  status=$status (see $d/server.log)"
        tail -20 "$d/server.log" > "$d/failure_tail.txt"
        sudo -n dmesg 2>/dev/null | grep -iE "out of memory|oom-kill|killed process" | tail -5 >> "$d/failure_tail.txt"
      fi

      # llama.cpp's own accounting, e.g. "CPU_Mapped model buffer size = 3895.12 MiB"
      grep -E "buffer size|llama_kv_cache.*size =" "$d/server.log" > "$d/buffers.txt"
      sumbuf() { grep -E "$1 buffer size" "$d/buffers.txt" | grep -oE '= *[0-9.]+ MiB' | grep -oE '[0-9.]+' | awk '{s+=$1} END {if (NR) printf "%.1f", s}'; }
      model_buf=$(sumbuf model); kv_buf=$(sumbuf KV); comp_buf=$(sumbuf compute)

      temp=$(vc measure_temp | grep -oE '[0-9]+\.[0-9]+')
      thr=$(vc get_throttled | cut -d= -f2)

      echo "$mname,$fbytes,$ctx,$kv,$MLOCK,$status,$cold,$load_s,$vmhwm,$vmrss,$ranon,$rfile,$(meminfo_kb MemTotal),$idle_avail,$loaded_avail,$swap_idle,$swap_loaded,$model_buf,$kv_buf,$comp_buf,$temp,$thr" >> "$CSV"
      echo "  status=$status load=${load_s}s VmHWM=${vmhwm:-?} kB  model=${model_buf:-?} kv=${kv_buf:-?} compute=${comp_buf:-?} MiB"
    done
  done
done

echo "throttled at end: $(vc get_throttled)" >> "$OUT/metadata.txt"
echo "[$(date +%T)] done -> $CSV"
echo "Summarize: python3 scripts/summarize_memory.py $OUT"
