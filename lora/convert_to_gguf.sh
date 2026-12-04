#!/usr/bin/env bash
# convert_to_gguf.sh - step 4b: make the files the Pi runs, both as F16.
#
#   ADAPTER=runs/lora_r16/adapter NAME=lora-r16 bash lora/convert_to_gguf.sh
#
# Produces in $MODELS:
#   qwen3-1.7b-<NAME>-f16.gguf          merged model (adapter folded in). Same size and speed as
#                                       qwen3-1.7b-f16.gguf. Use this for the final lineage step.
#   qwen3-1.7b-<NAME>-adapter-f16.gguf  adapter only. Load on top of qwen3-1.7b-f16.gguf with
#                                       llama-server --lora (quick A/B; costs some speed).
#   qwen3-1.7b-<NAME>-sha256.txt
#
# Use llama.cpp at the Pi's commit (efbf6e80a) so the GGUF layout matches the Pi build.
set -euo pipefail

ADAPTER=${ADAPTER:?set ADAPTER to the adapter folder from lora.train_lora}
NAME=${NAME:?set NAME, e.g. lora-r16}
BASE=${BASE:-$HOME/models/Qwen3-1.7B}
MODELS=${MODELS:-$HOME/models}
LLAMA_DIR=${LLAMA_DIR:-$HOME/llama.cpp}
EXPECTED_COMMIT=${EXPECTED_COMMIT:-efbf6e80a}

commit=$(git -C "$LLAMA_DIR" rev-parse --short=9 HEAD 2>/dev/null || echo unknown)
if [[ "$commit" != "$EXPECTED_COMMIT"* ]]; then
  echo "WARNING: llama.cpp is at $commit, the Pi build is $EXPECTED_COMMIT. Check it out or record the difference." >&2
fi

merged_hf="$MODELS/Qwen3-1.7B-$NAME"
merged_gguf="$MODELS/qwen3-1.7b-$NAME-f16.gguf"
adapter_gguf="$MODELS/qwen3-1.7b-$NAME-adapter-f16.gguf"

echo "[$(date +%T)] merge -> $merged_hf"
python3 -m lora.merge_lora --model "$BASE" --adapter "$ADAPTER" --out "$merged_hf"

echo "[$(date +%T)] merged model -> $merged_gguf"
python3 "$LLAMA_DIR/convert_hf_to_gguf.py" "$merged_hf" --outtype f16 --outfile "$merged_gguf"

echo "[$(date +%T)] adapter only -> $adapter_gguf"
python3 "$LLAMA_DIR/convert_lora_to_gguf.py" "$ADAPTER" --base "$BASE" --outtype f16 --outfile "$adapter_gguf"

{
  echo "# llama.cpp commit: $commit"
  echo "# base: $BASE  adapter: $ADAPTER"
  echo "# date: $(date -Iseconds 2>/dev/null || date)"
  cd "$MODELS"
  for f in "$(basename "$merged_gguf")" "$(basename "$adapter_gguf")"; do
    if command -v sha256sum >/dev/null; then sha256sum "$f"; else shasum -a 256 "$f"; fi
  done
} > "$MODELS/qwen3-1.7b-$NAME-sha256.txt"

ls -l "$merged_gguf" "$adapter_gguf"
echo "Next: score on the GPU first (lora/eval_test.sh), then copy the merged GGUF to the Pi."
