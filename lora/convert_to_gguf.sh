#!/usr/bin/env bash
# convert_to_gguf.sh - step 4: turn a trained adapter into the GGUF files the Pi runs.
#
# Qwen3-1.7B, deployed as F16 (default):
#   ADAPTER=runs/lora_r16/adapter_best NAME=lora-r16 bash lora/convert_to_gguf.sh
#
# Qwen3-4B, deployed quantized (F16 4B does not fit the Pi's 8 GB at 16k context). Same route as
# scripts/make_qwen3_4b_ggufs.sh: lossless BF16 master, then llama-quantize, plain (no imatrix):
#   BASE=~/models/Qwen3-4B PREFIX=qwen3-4b MASTER_TYPE=bf16 QUANTS="Q8_0 Q4_K_M" \
#   ADAPTER=runs/lora4b_r16/adapter_best NAME=lora-r16 bash lora/convert_to_gguf.sh
#
# Produces:
#   $MASTER_DIR/<PREFIX>-<NAME>-<master>.gguf    merged model at MASTER_TYPE (f16 or bf16).
#                                                1.7B: this is the file the Pi runs.
#   $MODELS/<PREFIX>-<NAME>-<quant>.gguf         one per QUANTS entry, made from the master.
#   $MODELS/<PREFIX>-<NAME>-adapter-f16.gguf     adapter only, for llama-server --lora on the
#                                                unchanged base GGUF (quick A/B; some speed cost).
#   $MODELS/<PREFIX>-<NAME>-sha256.txt
#
# Use llama.cpp at the Pi's commit (efbf6e80a) so the GGUF layout and quantization match the Pi.
set -euo pipefail

ADAPTER=${ADAPTER:?set ADAPTER to the adapter folder from lora.train_lora}
NAME=${NAME:?set NAME, e.g. lora-r16}
BASE=${BASE:-$HOME/models/Qwen3-1.7B}
PREFIX=${PREFIX:-qwen3-1.7b}
MASTER_TYPE=${MASTER_TYPE:-f16}
QUANTS=${QUANTS:-}
MODELS=${MODELS:-$HOME/models}
MASTER_DIR=${MASTER_DIR:-$MODELS}           # 4B: point this at scratch disk; the master is ~8 GB
LLAMA_DIR=${LLAMA_DIR:-$HOME/llama.cpp}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-efbf6e80a}
PY=${PY:-python3}
QUANTIZE=${QUANTIZE:-}

case "$MASTER_TYPE" in f16|bf16) ;; *) echo "MASTER_TYPE must be f16 or bf16" >&2; exit 1 ;; esac
if [[ -n "$QUANTS" && -z "$QUANTIZE" ]]; then
  for b in build-baseline build-cuda build; do
    [[ -x "$LLAMA_DIR/$b/bin/llama-quantize" ]] && QUANTIZE="$LLAMA_DIR/$b/bin/llama-quantize" && break
  done
  [[ -x "${QUANTIZE:-}" ]] || { echo "llama-quantize not found; build it or set QUANTIZE=" >&2; exit 1; }
fi

commit=$(git -C "$LLAMA_DIR" rev-parse --short=9 HEAD 2>/dev/null || echo unknown)
if [[ "$commit" != "$EXPECTED_COMMIT"* ]]; then
  echo "WARNING: llama.cpp is at $commit, the Pi build is $EXPECTED_COMMIT. Check it out or record the difference." >&2
fi

mkdir -p "$MODELS" "$MASTER_DIR"
merged_hf=${MERGED_DIR:-$MODELS/${PREFIX}-$NAME-hf}   # set MERGED_DIR to keep this folder elsewhere
master="$MASTER_DIR/$PREFIX-$NAME-$MASTER_TYPE.gguf"
adapter_gguf="$MODELS/$PREFIX-$NAME-adapter-f16.gguf"
outputs=("$master" "$adapter_gguf")

echo "[$(date +%T)] merge -> $merged_hf"
"$PY" -m lora.merge_lora --model "$BASE" --adapter "$ADAPTER" --out "$merged_hf"

echo "[$(date +%T)] merged model ($MASTER_TYPE) -> $master"
"$PY" "$LLAMA_DIR/convert_hf_to_gguf.py" "$merged_hf" --outtype "$MASTER_TYPE" --outfile "$master"

for q in $QUANTS; do
  out="$MODELS/$PREFIX-$NAME-$(echo "$q" | tr '[:upper:]' '[:lower:]').gguf"
  echo "[$(date +%T)] quantize $q -> $out"
  "$QUANTIZE" "$master" "$out" "$q" 2>&1 | tail -2
  outputs+=("$out")
done

echo "[$(date +%T)] adapter only -> $adapter_gguf"
"$PY" "$LLAMA_DIR/convert_lora_to_gguf.py" "$ADAPTER" --base "$BASE" --outtype f16 --outfile "$adapter_gguf"

{
  echo "# llama.cpp commit: $commit"
  echo "# base: $BASE  adapter: $ADAPTER  master: $MASTER_TYPE  quants: ${QUANTS:-none}"
  echo "# date: $(date -Iseconds 2>/dev/null || date)"
  for f in "${outputs[@]}"; do
    if command -v sha256sum >/dev/null; then sha256sum "$f"; else shasum -a 256 "$f"; fi
  done
} > "$MODELS/$PREFIX-$NAME-sha256.txt"

ls -l "${outputs[@]}"
echo "Next: score on the GPU (lora/eval.sh) against the base model in the SAME format, then the Pi."
