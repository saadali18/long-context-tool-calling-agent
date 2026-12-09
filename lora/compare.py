"""Mean and spread of BFCL scores across seeds, one row per configuration.

  python3 -m lora.compare results/lora_eval/*_val_seed*

Folders are grouped by name with the trailing _seed<N> removed.
"""

from __future__ import annotations

import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

METRICS = [("official_per_turn_accuracy", "turn acc (official)"),
           ("official_session_success_rate", "session success"),
           ("harness_per_turn_accuracy", "turn acc (harness)")]


def fmt(vals: list[float]) -> str:
    if not vals:
        return "-"
    m = st.mean(vals)
    return f"{m:.3f} ± {st.stdev(vals):.3f}" if len(vals) > 1 else f"{m:.3f}"


def main(argv=None):
    dirs = [Path(p) for p in (argv if argv is not None else sys.argv[1:])]
    groups: dict[str, list[dict]] = defaultdict(list)
    for d in dirs:
        f = d / "bfcl_scores.json"
        if f.exists():
            groups[re.sub(r"_seed\d+$", "", d.name)].append(json.loads(f.read_text()))
    if not groups:
        sys.exit("no bfcl_scores.json found")
    head = ["config", "seeds"] + [h for _, h in METRICS] + ["calls matched/expected"]
    rows = []
    for name, runs in sorted(groups.items()):
        calls = [r["tool_calls"]["matched"] / max(r["tool_calls"]["expected"], 1) for r in runs if "tool_calls" in r]
        rows.append([name, str(len(runs))] + [fmt([r[k] for r in runs if k in r]) for k, _ in METRICS] + [fmt(calls)])
    widths = [max(len(str(x)) for x in col) for col in zip(head, *rows)]
    for r in [head, ["-" * w for w in widths]] + rows:
        print("  ".join(str(x).ljust(w) for x, w in zip(r, widths)))


if __name__ == "__main__":
    main()
