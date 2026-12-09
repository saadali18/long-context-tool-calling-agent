"""Compare two groups of harness runs, task by task (before vs after a change).

Works for both kinds of runs we have:
  - Pi latency runs: one folder per task (e.g. results/pi_q8_0_fa0_t2_cache_think_100_cap500).
  - GPU accuracy runs: one folder per seed, 18 tasks each.
All sessions on one side are grouped by task id and averaged (so 3 seeds -> mean).

  # Task 7 on the Pi: same model, without vs with the tool-output filter
  python3 -m harness.compare_runs \
      --before results/pi_q8_0_fa0_t2_cache_think_*_cap500 \
      --after  results/pi_q8_0_fa0_t2_cache_think_*_cap500_filt  --md results/compare_filter_pi.md

  # Task 7 on the GPU: 3 seeds each side
  python3 -m harness.compare_runs \
      --before results/gpu_fp16_fa0_cache_think_18_tasks_seed? \
      --after  results/gpu_fp16_fa0_cache_think_18_tasks_filt_seed?

Prints a per-task table and a summary. Only tasks present on both sides are compared.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path


def load_side(folders: list[str]) -> dict:
    """-> {"sessions": {task: [session, ...]}, "runs": [per-folder summary], "tool": {task: [raw, shown]}}"""
    sessions, runs, tool = defaultdict(list), [], defaultdict(lambda: [0, 0])
    for f in folders:
        p = Path(f)
        sj = p / "sessions.jsonl"
        if not sj.is_file():
            print(f"  (skipped {p}: no sessions.jsonl)")
            continue
        rows = [json.loads(line) for line in sj.open() if line.strip()]
        for s in rows:
            sessions[s["task"]].append(s)
        run = {"folder": str(p), "n_sessions": len(rows),
               "turns_passed": sum(s["turns_passed"] for s in rows),
               "turns_run": sum(s["n_turns_run"] for s in rows),
               "sessions_ok": sum(bool(s["session_success"]) for s in rows)}
        sc = p / "bfcl_scores.json"
        if sc.is_file():
            run["official_per_turn"] = json.loads(sc.read_text()).get("official_per_turn_accuracy")
        rq = p / "requests.jsonl"
        if rq.is_file():
            for line in rq.open():
                r = json.loads(line)
                for c in r.get("calls", []):
                    raw = c.get("result_chars") or 0
                    tool[r["task"]][0] += raw
                    tool[r["task"]][1] += c.get("shown_chars", raw)  # older runs: model saw the raw text
        runs.append(run)
    return {"sessions": sessions, "runs": runs, "tool": tool}


def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def task_row(ss: list[dict], tool) -> dict:
    n = len(ss)
    return {
        "n": n,
        "turns": f"{mean([s['turns_passed'] for s in ss]):.1f}/{ss[0]['n_turns_run']}",
        "turn_frac": sum(s["turns_passed"] for s in ss) / max(1, sum(s["n_turns_run"] for s in ss)),
        "ok": sum(bool(s["session_success"]) for s in ss),
        "wall_min": mean([s["session_wall_ms"] / 60000 for s in ss]),
        "max_ctx": mean([s.get("max_context_tokens") for s in ss]),
        "prefilled": mean([s.get("total_reprocessed_tokens") for s in ss]),
        "decoded": mean([s.get("total_decode_tokens") for s in ss]),
        "tool_shown": tool[1] / n if tool[0] else None,
        "aborted": sum(bool(s.get("aborted")) for s in ss),
    }


def fmt(x, nd=0):
    if x is None:
        return "-"
    return f"{x:,.{nd}f}"


def ratio(a, b):
    return f"{a / b:.2f}x" if a and b else "-"


def summary(side: dict) -> dict:
    runs = side["runs"]
    # pooled over all turns; the spread across folders is shown only for seed runs
    # (several tasks per folder), not for one-task-per-folder Pi runs
    seeds = len(runs) > 1 and all(r["n_sessions"] > 1 for r in runs)
    pooled = sum(r["turns_passed"] for r in runs) / max(1, sum(r["turns_run"] for r in runs))
    per_turn = [r["turns_passed"] / r["turns_run"] for r in runs if r["turns_run"]]
    off = [r["official_per_turn"] for r in runs if r.get("official_per_turn") is not None]
    return {"folders": len(runs),
            "harness_per_turn": (pooled, st.stdev(per_turn) if seeds else None),
            "official_per_turn": (mean(off) if seeds or len(off) == 1 else None,
                                  st.stdev(off) if seeds and len(off) > 1 else None),
            "sessions_ok": sum(r["sessions_ok"] for r in runs), "sessions": sum(r["n_sessions"] for r in runs)}


def pct(ms):
    m, sd = ms
    if m is None:
        return "-"
    return f"{m:.1%}" + (f" ± {sd:.1%}" if sd is not None else "")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--before", nargs="+", required=True, help="run folders without the change")
    ap.add_argument("--after", nargs="+", required=True, help="run folders with the change")
    ap.add_argument("--labels", nargs=2, default=["before", "after"])
    ap.add_argument("--md", help="also write the tables as Markdown here")
    ap.add_argument("--json", help="also write all numbers as JSON here")
    a = ap.parse_args()

    A, B = load_side(a.before), load_side(a.after)
    tasks = sorted(set(A["sessions"]) & set(B["sessions"]))
    only = sorted(set(A["sessions"]) ^ set(B["sessions"]))
    if not tasks:
        raise SystemExit("no task appears on both sides")
    la, lb = a.labels

    head = ["task", f"turns {la}", f"turns {lb}", f"min {la}", f"min {lb}", "speed-up",
            f"max ctx {la}", f"max ctx {lb}", f"prefilled {la}", f"prefilled {lb}",
            f"tool chars {la}", f"tool chars {lb}"]
    rows, out = [], {"tasks": {}}
    tot = defaultdict(float)
    for t in tasks:
        x, y = task_row(A["sessions"][t], A["tool"][t]), task_row(B["sessions"][t], B["tool"][t])
        out["tasks"][t] = {la: x, lb: y}
        for k in ("wall_min", "prefilled", "decoded"):
            tot[k + "_a"] += x[k] or 0
            tot[k + "_b"] += y[k] or 0
        rows.append([t.replace("multi_turn_long_context_", "bfcl_"), x["turns"], y["turns"],
                     fmt(x["wall_min"], 1), fmt(y["wall_min"], 1), ratio(x["wall_min"], y["wall_min"]),
                     fmt(x["max_ctx"]), fmt(y["max_ctx"]), fmt(x["prefilled"]), fmt(y["prefilled"]),
                     fmt(x["tool_shown"]), fmt(y["tool_shown"])])
    rows.append(["TOTAL", "", "", fmt(tot["wall_min_a"], 1), fmt(tot["wall_min_b"], 1),
                 ratio(tot["wall_min_a"], tot["wall_min_b"]), "", "",
                 fmt(tot["prefilled_a"]), fmt(tot["prefilled_b"]), "", ""])

    sa, sb = summary(A), summary(B)
    out["summary"] = {la: sa, lb: sb}
    srows = [["run folders", str(sa["folders"]), str(sb["folders"])],
             ["sessions passed", f"{sa['sessions_ok']}/{sa['sessions']}", f"{sb['sessions_ok']}/{sb['sessions']}"],
             ["per-turn accuracy (harness)", pct(sa["harness_per_turn"]), pct(sb["harness_per_turn"])],
             ["per-turn accuracy (BFCL official)", pct(sa["official_per_turn"]), pct(sb["official_per_turn"])],
             ["total session time (min, compared tasks)", fmt(tot["wall_min_a"], 1), fmt(tot["wall_min_b"], 1)]]

    def table(h, rs):
        w = [max(len(str(r[i])) for r in [h] + rs) for i in range(len(h))]
        lines = ["  ".join(str(c).ljust(w[i]) if i == 0 else str(c).rjust(w[i]) for i, c in enumerate(r)) for r in [h] + rs]
        lines.insert(1, "-" * len(lines[0]))
        return "\n".join(lines)

    def md(h, rs):
        return "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(r) + " |" for r in rs])

    print(table(head, rows))
    print()
    print(table(["", la, lb], srows))
    if only:
        print(f"\nnot compared (only on one side): {', '.join(only)}")
    print("\nmin = session wall time in minutes; prefilled = tokens the server actually processed "
          "(cache hits excluded); tool chars = characters of tool output the model saw.")
    if a.md:
        Path(a.md).write_text(f"## Per task\n\n{md(head, rows)}\n\n## Summary\n\n{md(['', la, lb], srows)}\n")
        print(f"-> {a.md}")
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=2, default=str))
        print(f"-> {a.json}")


if __name__ == "__main__":
    main()
