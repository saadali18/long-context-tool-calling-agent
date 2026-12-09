#!/usr/bin/env bash
# make_qwen3_4b_ggufs.sh - build the Qwen3-4B GGUF files for the size/precision experiment.
# Run on a HOST machine (laptop / lab PC), not on the Pi: the BF16 master is ~8 GB.
#
#   LLAMA_DIR=~/llama.cpp bash scripts/make_qwen3_4b_ggufs.sh
#   QUANTS="Q8_0 Q6_K Q4_K_M Q4_0" bash scripts/make_qwen3_4b_ggufs.sh
#
# Produces in $MODELS:
#   qwen3-4b-bf16.gguf          lossless master copy (Qwen3 ships BF16 weights); every quant is made from it
#   qwen3-4b-<quant>.gguf       one file per entry in $QUANTS (plain quantization, no imatrix)
#   qwen3-4b-sha256.txt         checksums, commit into the results folder
#
# Use the same llama.cpp commit as the Pi (efbf6e80a) so the GGUF layout and the
# quantization code match what the Pi runs.

set -euo pipefail

HF_REPO=${HF_REPO:-Qwen/Qwen3-4B}
LLAMA_DIR=${LLAMA_DIR:-$HOME/llama.cpp}
MODELS=${MODELS:-$HOME/models}
SRC=${SRC:-$MODELS/Qwen3-4B}
QUANTS=${QUANTS:-Q8_0 Q4_K_M Q4_0}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-efbf6e80a}
QUANTIZE=${QUANTIZE:-}

if [[ -z "$QUANTIZE" ]]; then
  for b in build-baseline build; do
    [[ -x "$LLAMA_DIR/$b/bin/llama-quantize" ]] && QUANTIZE="$LLAMA_DIR/$b/bin/llama-quantize" && break
  done
fi
[[ -x "${QUANTIZE:-}" ]] || { echo "llama-quantize not found; build llama.cpp or set QUANTIZE=" >&2; exit 1; }

commit=$(git -C "$LLAMA_DIR" rev-parse --short=9 HEAD 2>/dev/null || echo unknown)
if [[ "$commit" != "$EXPECTED_COMMIT"* ]]; then
  echo "WARNING: llama.cpp is at $commit, the Pi build is $EXPECTED_COMMIT." >&2
  echo "         Check out $EXPECTED_COMMIT (or record the difference) before quantizing." >&2
fi

mkdir -p "$MODELS"
master="$MODELS/qwen3-4b-bf16.gguf"

# 1. original weights (keep them: imatrix, pruning and LoRA all start from here)
if [[ ! -f "$SRC/config.json" ]]; then
  echo "[$(date +%T)] downloading $HF_REPO -> $SRC"
  hf download "$HF_REPO" --local-dir "$SRC"
fi

# 2. lossless BF16 master
if [[ ! -f "$master" ]]; then
  echo "[$(date +%T)] converting to BF16 GGUF -> $master"
  python3 "$LLAMA_DIR/convert_hf_to_gguf.py" "$SRC" --outtype bf16 --outfile "$master"
fi

# 3. one quantized file per format
for q in $QUANTS; do
  out="$MODELS/qwen3-4b-$(echo "$q" | tr '[:upper:]' '[:lower:]').gguf"
  if [[ -f "$out" ]]; then
    echo "[$(date +%T)] exists, skipping: $out"
    continue
  fi
  echo "[$(date +%T)] quantizing $q -> $out"
  "$QUANTIZE" "$master" "$out" "$q" 2>&1 | tail -3
done

# 4. checksums + provenance
{
  echo "# llama.cpp commit: $commit"
  echo "# source: $HF_REPO ($(git -C "$SRC" rev-parse HEAD 2>/dev/null || echo 'hf download'))"
  echo "# date: $(date -Iseconds 2>/dev/null || date)"
  cd "$MODELS"
  for f in qwen3-4b-*.gguf; do
    if command -v sha256sum >/dev/null; then sha256sum "$f"; else shasum -a 256 "$f"; fi
  done
} > "$MODELS/qwen3-4b-sha256.txt"

echo
ls -l "$MODELS"/qwen3-4b-*.gguf
echo
echo "Copy to the Pi (the BF16 master stays on the host):"
files=""
for q in $QUANTS; do files+=" $MODELS/qwen3-4b-$(echo "$q" | tr '[:upper:]' '[:lower:]').gguf"; done
echo "  scp$files $MODELS/qwen3-4b-sha256.txt edge_maria@edge-9:~/models/"
