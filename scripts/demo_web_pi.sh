#!/bin/bash
# Task 8 live demo, web dashboard: starts llama-server with the final stack on the Pi, warms the
# prompt cache, and serves the dashboard on port 8000. Open it from the laptop on the same network:
#   http://edge-9.local:8000        (or: ssh -L 8000:localhost:8000 edge_maria@edge-9.local  ->  http://localhost:8000)
#
#   bash scripts/demo_web_pi.sh
#   MODEL=qwen3-1.7b-q4_k_m-traces bash scripts/demo_web_pi.sh     # another model in ~/models (no .gguf)
#
# Options: MODEL (default qwen3-4b-q4_k_m-traces, the final model)  CTX (default 8192)  PORT (default 8000)
#          TASK (default a1_demo_1, in no split)  THINKING=on|off  SERVER_EXTRA="extra llama-server flags"
# Ctrl-C stops the dashboard and the server. Fallbacks: bash scripts/demo_pi.sh (terminal) and
# results/demo/demo_player.html (recording).
cd "$(dirname "$0")/.." || exit 1
B="third_party/gorilla/berkeley-function-call-leaderboard"
MODEL="${MODEL:-qwen3-4b-q4_k_m-traces}"
CTX="${CTX:-8192}"
PORT="${PORT:-8000}"
TASK="${TASK:-a1_demo_1}"
THINKING="${THINKING:-on}"
BIN="$HOME/llama.cpp/build-baseline/bin/llama-server"
[ -f "$HOME/models/$MODEL.gguf" ] || { echo "model not found: $HOME/models/$MODEL.gguf"; exit 1; }
[ -x "$BIN" ] || { echo "llama-server not found: $BIN"; exit 1; }
pgrep -x llama-server >/dev/null && { echo "a llama-server is already running (pkill -x llama-server)"; exit 1; }

SERVER="$BIN -m $HOME/models/$MODEL.gguf -c $CTX -t 2 -tb 4 -fa off --jinja -np 1 --port 8080 --cache-ram 0 ${SERVER_EXTRA:-}"
IP=$(hostname -I 2>/dev/null | awk '{print $1}')
echo "Pi: $(vcgencmd measure_temp 2>/dev/null) $(vcgencmd get_throttled 2>/dev/null)  model=$MODEL ctx=$CTX task=$TASK"
echo "Open on the laptop:  http://$(hostname).local:$PORT   or   http://$IP:$PORT"
echo "(server start ~5 s, then ~3 min warm-up; the page shows 'warming up' and enables the buttons when ready)"
exec python3 -m harness.demo_web --bfcl-root "$B" --task "$TASK" --ctx "$CTX" --thinking "$THINKING" \
  --port "$PORT" --launch-server "$SERVER"
