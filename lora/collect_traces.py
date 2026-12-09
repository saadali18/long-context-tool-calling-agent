"""Run the harness and also save every request in full, for LoRA training data.

The normal harness keeps only summaries (reasoning cut to 4,000 characters, no message
history), which is not enough to rebuild what the model saw. This wrapper runs
`harness.run` unchanged and adds one file to the run folder:

  transcripts.jsonl   one line per model request:
                      {"task", "turn", "step", "seed", "finish_reason",
                       "messages": the exact list sent to llama-server,
                       "tools": the tool schemas sent,
                       "response": {"content", "reasoning_content", "tool_calls"}}

Every harness argument works as usual. Only use the dev split for training data:

  python -m lora.collect_traces --bfcl-root "$B" \
      --split splits/tasks_TradingBot_MessageAPI.json --which trace \
      --extra-tasks data/long_tasks.jsonl --seed 3 --out results/lora_traces/seed3

`lora/sample_dev.sh` loops this over several seeds.
"""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness import run as harness_run  # noqa: E402
from harness.llm_client import LlamaServer  # noqa: E402

_last: dict = {}          # the most recent chat() call, consumed by the request logger
_writer = {"f": None}     # transcripts.jsonl handle, opened lazily inside --out


def _arg(name: str, default=None):
    argv = sys.argv[1:]
    for i, tok in enumerate(argv):
        if tok == name and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(name + "="):
            return tok.split("=", 1)[1]
    return default


class RecordingServer(LlamaServer):
    """LlamaServer that remembers the exact request and response of the last chat() call."""

    def chat(self, messages, tools, **kw):
        out = super().chat(messages, tools, **kw)
        choice = out["choices"][0]
        msg = choice["message"]
        _last.clear()
        _last.update(
            messages=copy.deepcopy(messages),
            tools=tools,
            finish_reason=choice.get("finish_reason"),
            response={
                "content": msg.get("content") or "",
                "reasoning_content": msg.get("reasoning_content") or "",
                "tool_calls": copy.deepcopy(msg.get("tool_calls") or []),
            },
        )
        return out


def _write(rec: dict) -> None:
    if _writer["f"] is None:
        out = Path(_arg("--out"))
        out.mkdir(parents=True, exist_ok=True)
        _writer["f"] = open(out / "transcripts.jsonl", "a", buffering=1, encoding="utf-8")
    _writer["f"].write(json.dumps(rec, ensure_ascii=False) + "\n")


_orig_run_session = harness_run.run_session


def run_session(task, bfcl, server, classes, cfg, log_request, monitor=None):
    """harness.runner.run_session, with each request also written to transcripts.jsonl."""

    def log_and_record(rec):
        log_request(rec)
        if not _last:          # nothing captured (should not happen): keep the run going
            return
        _write({
            "task": rec["task"], "turn": rec["turn"], "step": rec["step"],
            "seed": cfg.get("seed", 0), "thinking": cfg.get("thinking"),
            "finish_reason": _last["finish_reason"],
            "messages": _last["messages"], "tools": _last["tools"],
            "response": _last["response"],
        })
        _last.clear()

    return _orig_run_session(task, bfcl, server, classes, cfg, log_and_record, monitor)


def main():
    if not _arg("--out"):
        sys.exit("--out is required")
    harness_run.LlamaServer = RecordingServer
    harness_run.run_session = run_session
    try:
        harness_run.main()
    finally:
        if _writer["f"] is not None:
            _writer["f"].close()


if __name__ == "__main__":
    main()
