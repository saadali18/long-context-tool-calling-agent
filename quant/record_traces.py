"""Run harness.run unchanged and save every request and reply in full (calibration traces).

The harness logs only summaries (no message history, reasoning cut to 4,000 characters),
which is not enough to rebuild what the model saw. This wrapper adds one file to --out:

  transcripts.jsonl   one line per model request:
                      {"messages": exact list sent, "tools": schemas sent,
                       "response": {"content", "reasoning_content", "tool_calls"}}

Use the trace split only, so no test task reaches the importance matrix:

  python3 -m quant.record_traces --bfcl-root "$B" --split splits/tasks_TradingBot_MessageAPI.json \
      --which trace --extra-tasks data/long_tasks.jsonl --server-url http://127.0.0.1:8100 \
      --cache-prompt --seed 0 --out <dir>
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import llm_client  # noqa: E402
from harness import run as harness_run  # noqa: E402


def _out_dir() -> Path:
    argv = sys.argv[1:]
    for index, token in enumerate(argv):
        if token == "--out" and index + 1 < len(argv):
            return Path(argv[index + 1])
        if token.startswith("--out="):
            return Path(token.split("=", 1)[1])
    raise SystemExit("--out is required")


def main() -> None:
    which = None
    argv = sys.argv[1:]
    for index, token in enumerate(argv):
        if token == "--which" and index + 1 < len(argv):
            which = argv[index + 1]
    if which == "test":
        raise SystemExit("refusing to record traces on the test split")

    out_dir = _out_dir()
    out_dir.mkdir(parents = True, exist_ok = True)
    transcript_file = open(out_dir / "transcripts.jsonl", "a", encoding = "utf-8")
    original_chat = llm_client.LlamaServer.chat

    def recording_chat(self, messages, tools, **kwargs):
        reply = original_chat(self, messages, tools, **kwargs)
        message = reply["choices"][0]["message"]
        record = {
            "messages": copy.deepcopy(messages),
            "tools": tools,
            "enable_thinking": kwargs.get("enable_thinking"),
            "finish_reason": reply["choices"][0].get("finish_reason"),
            "response": {
                "content": message.get("content"),
                "reasoning_content": message.get("reasoning_content"),
                "tool_calls": message.get("tool_calls"),
            },
        }
        transcript_file.write(json.dumps(record) + "\n")
        transcript_file.flush()
        return reply

    llm_client.LlamaServer.chat = recording_chat
    try:
        harness_run.main()
    finally:
        transcript_file.close()


if __name__ == "__main__":
    main()
