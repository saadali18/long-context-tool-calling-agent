"""Turn recorded trace-split sessions into calibration and evaluation text.

Input: transcripts.jsonl from quant.record_traces (trace split only).
Output, in --out:
  calib_traces.txt    importance-matrix text: for each calibration task, the last request of
                      the session rendered with the chat template plus the model's reply, then
                      every reply of those tasks (the thinking the history no longer shows)
  eval_traces.txt     the same for the held-out evaluation tasks (KL divergence only)
  corpus_stats.json   which task went where, characters, and the renderer used

Prompts are rendered by the running llama-server (POST /apply-template, the model's own
Jinja template, as in inference). Without that endpoint a ChatML approximation is used and
recorded in corpus_stats.json.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from harness.bfcl_env import BFCL  # noqa: E402
from harness.run import load_extra_tasks  # noqa: E402


def first_user_text(messages: list) -> str:
    return next((message.get("content") or "" for message in messages if message.get("role") == "user"), "")


def render_reply(response: dict) -> str:
    """Assistant reply in Qwen3's format: thinking block, text, tool calls, end of turn."""
    parts = []
    reasoning = (response.get("reasoning_content") or "").strip()
    if reasoning:
        parts.append(f"<think>\n{reasoning}\n</think>\n\n")
    content = (response.get("content") or "").strip()
    if content:
        parts.append(content)
    for tool_call in response.get("tool_calls") or []:
        function = tool_call.get("function", {})
        arguments = function.get("arguments", "{}")
        try:
            arguments = json.loads(arguments) if isinstance(arguments, str) else arguments
        except json.JSONDecodeError:
            pass
        call_json = json.dumps({"name": function.get("name"), "arguments": arguments}, ensure_ascii = False)
        parts.append(f"\n<tool_call>\n{call_json}\n</tool_call>")
    return "".join(parts) + "<|im_end|>\n"


def render_chatml(messages: list, tools: list) -> str:
    """Fallback renderer close to Qwen3's template (tools in the system block)."""
    tool_lines = "\n".join(json.dumps(tool, ensure_ascii = False) for tool in tools)
    text = ("<|im_start|>system\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            f"<tools>\n{tool_lines}\n</tools><|im_end|>\n")
    for message in messages:
        role = message.get("role")
        if role == "tool":
            text = text + f"<|im_start|>user\n<tool_response>\n{message.get('content', '')}\n</tool_response><|im_end|>\n"
        elif role == "assistant":
            text = text + "<|im_start|>assistant\n" + render_reply({"content": message.get("content"),
                                                                    "tool_calls": message.get("tool_calls")})
        else:
            text = text + f"<|im_start|>{role}\n{message.get('content', '')}<|im_end|>\n"
    return text + "<|im_start|>assistant\n"


def render_prompt(server_url: str | None, messages: list, tools: list) -> tuple:
    """(prompt text, renderer name)."""
    if server_url:
        body = {"messages": messages, "tools": tools, "chat_template_kwargs": {"enable_thinking": True}}
        request = urllib.request.Request(server_url.rstrip("/") + "/apply-template", data = json.dumps(body).encode(),
                                         headers = {"Content-Type": "application/json"}, method = "POST")
        try:
            with urllib.request.urlopen(request, timeout = 120) as response:
                prompt = json.loads(response.read()).get("prompt")
            if prompt:
                return prompt, "llama-server /apply-template"
        except Exception:
            pass
    return render_chatml(messages, tools), "chatml fallback"


def choose_eval_tasks(task_ids: list, count: int) -> list:
    """Deterministic held-out tasks: lowest SHA-1 of the task id."""
    ranked = sorted(task_ids, key = lambda task_id: hashlib.sha1(task_id.encode()).hexdigest())
    return sorted(ranked[:count])


def main() -> None:
    parser = argparse.ArgumentParser(description = __doc__, formatter_class = argparse.RawDescriptionHelpFormatter)
    parser.add_argument("transcripts", nargs = "+", help = "transcripts.jsonl files from quant.record_traces")
    parser.add_argument("--bfcl-root", required = True)
    parser.add_argument("--extra-tasks", default = "data/long_tasks.jsonl")
    parser.add_argument("--split", default = "splits/tasks_TradingBot_MessageAPI.json")
    parser.add_argument("--server-url", help = "llama-server with /apply-template (renders with the real template)")
    parser.add_argument("--eval-tasks", type = int, default = 5)
    parser.add_argument("--out", required = True)
    args = parser.parse_args()

    bfcl = BFCL(args.bfcl_root)
    tasks = bfcl.load_tasks()
    tasks.update(load_extra_tasks(args.extra_tasks))
    split = json.load(open(args.split, encoding = "utf-8"))
    test_ids = set(split["test"]) | set(split.get("extra_test", []))
    task_by_first_user = {}
    for task in tasks.values():
        if task.turns and task.turns[0]:
            task_by_first_user[task.turns[0][0]["content"]] = task.id

    records_by_task = {}
    for path in args.transcripts:
        for line in open(path, encoding = "utf-8"):
            if not line.strip():
                continue
            record = json.loads(line)
            task_id = task_by_first_user.get(first_user_text(record["messages"]))
            if task_id is None:
                continue
            if task_id in test_ids:
                raise SystemExit(f"test task {task_id} found in {path}: traces must come from the trace split")
            records_by_task.setdefault(task_id, []).append(record)
    if not records_by_task:
        raise SystemExit("no usable transcripts")

    eval_ids = choose_eval_tasks(list(records_by_task), min(args.eval_tasks, max(1, len(records_by_task) // 3)))
    calib_ids = sorted(task_id for task_id in records_by_task if task_id not in eval_ids)
    renderers = set()

    def documents(task_ids: list, with_all_replies: bool) -> list:
        texts = []
        for task_id in task_ids:
            records = records_by_task[task_id]
            last = max(records, key = lambda record: len(record["messages"]))
            prompt, renderer = render_prompt(args.server_url, last["messages"], last["tools"])
            renderers.add(renderer)
            texts.append(prompt + render_reply(last["response"]))
        if with_all_replies:
            replies = [render_reply(record["response"]) for task_id in task_ids for record in records_by_task[task_id]]
            texts.append("<|im_start|>assistant\n" + "<|im_start|>assistant\n".join(replies))
        return texts

    out_dir = Path(args.out)
    out_dir.mkdir(parents = True, exist_ok = True)
    calib_text = "\n".join(documents(calib_ids, with_all_replies = True))
    eval_text = "\n".join(documents(eval_ids, with_all_replies = False))
    (out_dir / "calib_traces.txt").write_text(calib_text, encoding = "utf-8")
    (out_dir / "eval_traces.txt").write_text(eval_text, encoding = "utf-8")
    stats = {
        "calib_tasks": calib_ids,
        "eval_tasks": eval_ids,
        "requests_recorded": sum(len(records) for records in records_by_task.values()),
        "calib_chars": len(calib_text),
        "eval_chars": len(eval_text),
        "renderer": sorted(renderers),
        "transcripts": [str(path) for path in args.transcripts],
    }
    (out_dir / "corpus_stats.json").write_text(json.dumps(stats, indent = 2))
    print(json.dumps(stats, indent = 2))


if __name__ == "__main__":
    main()
