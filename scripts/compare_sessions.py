#!/usr/bin/env python3
"""Compare Pi harness runs across configurations, one row per configuration over the same tasks.

    python3 scripts/compare_sessions.py results/pi_*_think_*_cap500
    python3 scripts/compare_sessions.py results/pi_*_cap500 --per-task

A configuration is the run folder name with the task id taken out, e.g.
pi_q4_k_m_fa0_t2_cache_think_{100,104,132,143}_cap500 -> pi_q4_k_m_fa0_t2_cache_think_*_cap500.
Each row sums or maxes the sessions.jsonl numbers over that configuration's tasks; the "tasks"
column lists which ones it has, so configurations are only comparable when it matches.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path

TASK_RE = re.compile(r"_(\d{3})_")


def load(run_dir: Path) -> dict | None:
    f = run_dir / "sessions.jsonl"
    if not f.exists() or not f.read_text().strip():
        return None
    s = json.loads(f.read_text().splitlines()[0])
    cmd = run_dir / "server_cmd.txt"
    s["_server_cmd"] = cmd.read_text().splitlines()[0] if cmd.exists() else ""
    return s


def turn_ms(s: dict) -> list[float]:
    return [t["wall_ms"] for t in s.get("turns", []) if t.get("wall_ms")]


def row(name: str, ss: list[tuple[str, dict]]) -> dict:
    sess = [s for _, s in ss]
    turns = [ms for s in sess for ms in turn_ms(s)]
    rss = [s.get("peak_server_rss_mib") or 0 for s in sess]
    return {
        "config": name,
        "tasks": ",".join(t for t, _ in ss),
        "sessions": f"{sum(bool(s['session_success']) for s in sess)}/{len(sess)}",
        "turns": f"{sum(s['turns_passed'] for s in sess)}/{sum(s['n_turns_run'] for s in sess)}",
        "valid calls": f"{sum(s.get('n_calls_valid', 0) for s in sess)}/{sum(s.get('n_calls', 0) for s in sess)}",
        "wall h": sum(s["session_wall_ms"] for s in sess) / 3.6e6,
        "prefill h": sum(s["total_prefill_ms"] for s in sess) / 3.6e6,
        "decode h": sum(s["total_decode_ms"] for s in sess) / 3.6e6,
        "turn min (mean)": (sum(turns) / len(turns) / 6e4) if turns else None,
        "1st call min": sum(s.get("warm_time_to_first_call_ms") or 0 for s in sess) / len(sess) / 6e4,
        "reprocessed": sum(s["total_reprocessed_tokens"] for s in sess),
        "cached": sum(s.get("total_cached_tokens") or 0 for s in sess),
        "decode tok/s": (sum(s["total_decode_tokens"] for s in sess)
                         / max(sum(s["total_decode_ms"] for s in sess) / 1000, 1e-9)),
        "peak MiB": max(rss) if rss else None,
        "max C": max((s.get("max_temp_c") or 0) for s in sess),
        "throttled": "yes" if any(s.get("throttled_during") for s in sess) else "no",
        "energy kJ": sum(s.get("energy_j_pmic") or 0 for s in sess) / 1000,
        "aborted": sum(1 for s in sess if s.get("aborted")),
    }


def fmt(v):
    if v is None:
        return "–"
    if isinstance(v, float):
        return f"{v:,.2f}" if v < 100 else f"{v:,.0f}"
    if isinstance(v, int):
        return f"{v:,}"
    return str(v)


def table(rows: list[dict]) -> str:
    cols = list(rows[0])
    out = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" if c in ("config", "tasks") else "---:" for c in cols) + "|"]
    out += ["| " + " | ".join(fmt(r[c]) for c in cols) + " |" for r in rows]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+", type=Path, help="harness output folders")
    ap.add_argument("--per-task", action="store_true", help="one row per run instead of per configuration")
    a = ap.parse_args()

    groups: dict[str, list[tuple[str, dict]]] = defaultdict(list)
    missing = []
    for d in sorted(a.runs):
        s = load(d)
        if s is None:
            missing.append(d.name)
            continue
        m = TASK_RE.search(d.name)
        task = m.group(1) if m else s.get("task", "?").rsplit("_", 1)[-1]
        key = d.name if a.per_task else TASK_RE.sub("_*_", d.name, count=1)
        groups[key].append((task, s))

    rows = [row(k, sorted(v)) for k, v in groups.items()]
    if not rows:
        raise SystemExit("no finished runs (sessions.jsonl) in the given folders")
    print(table(rows))
    print("\nwall/prefill/decode h and energy are summed over the tasks; turn min is the mean wall time per "
          "user turn; 1st call min is the mean warm time to the first call; peak MiB and max C are maxima.")
    if missing:
        print(f"\nnot finished (no sessions.jsonl): {', '.join(missing)}")


if __name__ == "__main__":
    main()
