"""Offline check for the Task 7 tool-output filter. No model needed.

Replays the ground-truth calls of every task in the split (13 BFCL test + 20 trace
+ our 6 long tasks) through the real BFCL backends, and reports:

  1. Safety: the largest list / string that a tool returns WITHOUT long-context
     filler. If these fit under the filter limits, the filter only cuts filler.
  2. Safety: every ground-truth argument value that was visible in an earlier raw
     output is still visible after filtering (else the model could not copy it).
  3. Savings: tool-output size per task, raw vs filtered, in characters and in
     tokens (exact with --tokenizer, else estimated from the repo's measured
     tokens-per-character for each tool, results/tool_tokens_qwen3_cap500.json).

  python3 scripts/check_filter_safety.py --bfcl-root <.../berkeley-function-call-leaderboard> \
      [--tokenizer ~/models/Qwen3-1.7B/tokenizer.json] [--out results/filter_safety.json]

Run scripts/cap_long_context.py on the BFCL copy first, as for every A1 run.
"""

from __future__ import annotations

import argparse
import ast
import copy
import importlib
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from harness import bfcl_env as env  # noqa: E402
from harness.context_filter import FilterConfig, filter_output  # noqa: E402
from harness.run import load_extra_tasks  # noqa: E402


def parse(text):
    try:
        return json.loads(text)
    except ValueError:
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return text


def walk_sizes(x, lists, strs, name):
    if isinstance(x, (list, tuple)):
        lists[name] = max(lists[name], len(x))
        for v in x:
            walk_sizes(v, lists, strs, name)
    elif isinstance(x, dict):
        for v in x.values():
            walk_sizes(v, lists, strs, name)
    elif isinstance(x, str):
        strs[name] = max(strs[name], len(x))


def scalars(v):
    if isinstance(v, (list, tuple)):
        for x in v:
            yield from scalars(x)
    elif isinstance(v, dict):
        for x in v.values():
            yield from scalars(x)
    else:
        yield v


def visible(val, text: str) -> bool:
    """Is the value written somewhere in the output text the model sees?"""
    if isinstance(val, bool) or val is None:
        return True  # flags, not copied from outputs
    if isinstance(val, float):
        return repr(val) in text or str(val) in text
    return str(val) in text


def instances(bfcl, classes, cfg, long_context):
    out = {}
    for c in classes:
        obj = getattr(importlib.import_module(bfcl.class_module[c]), c)()
        if c not in env.STATELESS:
            obj._load_scenario(copy.deepcopy(cfg.get(c, {})), long_context=long_context)
        out[c] = obj
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bfcl-root", required=True)
    ap.add_argument("--split", default=str(ROOT / "splits/tasks_TradingBot_MessageAPI.json"))
    ap.add_argument("--extra-tasks", default=str(ROOT / "data/long_tasks.jsonl"))
    ap.add_argument("--max-items", type=int, default=FilterConfig.max_items)
    ap.add_argument("--max-chars", type=int, default=FilterConfig.max_chars)
    ap.add_argument("--tokenizer", help="tokenizer.json of Qwen3 for exact counts (needs `pip install tokenizers`)")
    ap.add_argument("--out", help="write the report as JSON here")
    a = ap.parse_args()
    cfg = FilterConfig(a.max_items, a.max_chars)

    bfcl = env.BFCL(a.bfcl_root)
    tasks = bfcl.load_tasks()
    tasks.update(load_extra_tasks(a.extra_tasks))
    split = json.loads(Path(a.split).read_text())
    classes = split["classes"]
    groups = {g: split.get(g, []) for g in ("test", "trace", "extra_test", "extra_trace")}

    if a.tokenizer:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(a.tokenizer)
        count = lambda name, s: len(tok.encode(s).ids)  # noqa: E731
        token_note = f"exact, {a.tokenizer}"
    else:
        ref = json.loads((ROOT / "results/tool_tokens_qwen3_cap500.json").read_text())["per_tool"]
        ratio = {}
        count = lambda name, s: round(len(s) * ratio.get(name, 0.3))  # noqa: E731
        token_note = "estimated: chars x (measured tokens/char of that tool's raw output)"

    # 1. sizes without filler
    lists, strs = defaultdict(int), defaultdict(int)
    for g, ids in groups.items():
        for tid in ids:
            own = env.method_owner(instances(bfcl, classes, tasks[tid].initial_config, False))
            for turn in tasks[tid].ground_truth:
                for call in turn:
                    name, kw = env.parse_call_string(call, own)
                    walk_sizes(parse(env.execute(own, name, kw)), lists, strs, name)

    # 2 + 3. long-context replay, raw vs filtered
    lost, per_task, per_tool_chars = [], {}, defaultdict(lambda: [0, 0])
    raw_by_tool = defaultdict(list)
    for g, ids in groups.items():
        for tid in ids:
            own = env.method_owner(instances(bfcl, classes, tasks[tid].initial_config, True))
            seen_raw, seen_shown = [], []
            raw_c = shown_c = 0
            for ti, turn in enumerate(tasks[tid].ground_truth):
                for call in turn:
                    name, kw = env.parse_call_string(call, own)
                    for val in scalars(kw):
                        in_raw = any(visible(val, t) for t in seen_raw)
                        in_shown = any(visible(val, t) for t in seen_shown)
                        if in_raw and not in_shown:
                            lost.append({"task": tid, "turn": ti, "call": call, "value": val})
                    raw = env.execute(own, name, kw)
                    shown = filter_output(raw, cfg)
                    seen_raw.append(raw)
                    seen_shown.append(shown)
                    raw_by_tool[name].append((raw, shown))
            per_task[tid] = {"group": g}

    if not a.tokenizer:  # tokens/char per tool from the repo's measured raw token counts
        for name, pairs in raw_by_tool.items():
            mean_chars = sum(len(r) for r, _ in pairs) / len(pairs)
            if name in ref and mean_chars:
                ratio[name] = min(1.5, ref[name]["mean_tokens"] / mean_chars)

    # recompute per task with the counter now ready
    for g, ids in groups.items():
        for tid in ids:
            own = env.method_owner(instances(bfcl, classes, tasks[tid].initial_config, True))
            r_ch = s_ch = r_tk = s_tk = 0
            for turn in tasks[tid].ground_truth:
                for call in turn:
                    name, kw = env.parse_call_string(call, own)
                    raw = env.execute(own, name, kw)
                    shown = filter_output(raw, cfg)
                    r_ch += len(raw); s_ch += len(shown)
                    r_tk += count(name, raw); s_tk += count(name, shown)
                    per_tool_chars[name][0] += len(raw); per_tool_chars[name][1] += len(shown)
            per_task[tid].update(raw_chars=r_ch, shown_chars=s_ch, raw_tokens=r_tk, shown_tokens=s_tk)

    tot = {k: sum(t[k] for t in per_task.values()) for k in ("raw_chars", "shown_chars", "raw_tokens", "shown_tokens")}
    report = {
        "filter": cfg.as_dict(), "tokens": token_note,
        "max_list_len_without_filler": dict(lists), "max_string_len_without_filler": dict(strs),
        "filter_only_touches_filler": max(lists.values()) <= cfg.max_items and max(strs.values()) <= cfg.max_chars,
        "gt_values_lost_by_filter": lost,
        "totals": tot, "per_task": per_task,
        "per_tool_chars_raw_vs_shown": {k: v for k, v in sorted(per_tool_chars.items()) if v[0] != v[1]},
    }
    print(f"filter: {cfg.as_dict()}")
    print(f"largest real list / string (no filler): {max(lists.values())} items / {max(strs.values())} chars "
          f"-> filter only touches filler: {report['filter_only_touches_filler']}")
    print(f"ground-truth values hidden by the filter: {len(lost)}")
    print(f"tool output over all {len(per_task)} tasks (ground-truth calls only):")
    print(f"  chars  {tot['raw_chars']:>9,} -> {tot['shown_chars']:>7,}  ({1 - tot['shown_chars'] / tot['raw_chars']:.1%} less)")
    print(f"  tokens {tot['raw_tokens']:>9,} -> {tot['shown_tokens']:>7,}  ({1 - tot['shown_tokens'] / tot['raw_tokens']:.1%} less; {token_note})")
    print(f"{'task':<32}{'raw tok':>9}{'shown tok':>11}")
    for tid, t in per_task.items():
        print(f"{tid:<32}{t['raw_tokens']:>9,}{t['shown_tokens']:>11,}")
    if a.out:
        Path(a.out).write_text(json.dumps(report, indent=2, default=str))
        print(f"-> {a.out}")
    sys.exit(1 if lost or not report["filter_only_touches_filler"] else 0)


if __name__ == "__main__":
    main()
