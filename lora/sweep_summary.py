"""Task 6 pruning sweep: one table row per pruning level (lora/run_lora.sh prune_sweep).

  python3 -m lora.sweep_summary --out-dir outputs/lora --models outputs/lora/models --prefix qwen3-4b \
      --scores outputs/lora/results/lora_eval --levels 2 4 6 8

Per level: method and dropped layers (prune<N>_info.json), held-out perplexity before and after, the
Q4_K_M file size, and the test-split scores of the sweep seed (bfcl_scores.json). The first row is the
unpruned 4B Q4_K_M + traces imatrix with the same harness setup (seed 0 of the team's 3-seed baseline,
feature/harness-bfcl-scoring), so the sweep seed compares like for like. Prints Markdown.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

# results/gpu_4b_q4_k_m_traces_fa0_cache_think_18_tasks_filt_seed0/bfcl_scores.json (feature/harness-bfcl-scoring)
BASELINE_SEED0 = {"official_per_turn_accuracy": 0.8421, "official_session_success_rate": 0.6111,
                  "num_sessions": 18, "tool_calls": {"matched": 80, "expected": 90}}
BASELINE_MEAN = "0.829 ± 0.013 per turn, 30/54 sessions over seeds 0-2"
LAYERS = 36


def row(label, layers, method, dropped, ppl, size_gb, sc) -> list[str]:
    if sc:
        turn = f"{sc['official_per_turn_accuracy']:.3f}"
        sess = f"{round(sc['official_session_success_rate'] * sc.get('num_sessions', 18))}/{sc.get('num_sessions', 18)}"
        tc = sc.get("tool_calls", {})
        calls = f"{tc['matched']}/{tc['expected']}" if tc.get("expected") else "-"
    else:
        turn = sess = calls = "not scored"
    return [label, layers, method, dropped, ppl, size_gb, turn, sess, calls]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--models", required=True)
    ap.add_argument("--prefix", default="qwen3-4b")
    ap.add_argument("--scores", required=True)
    ap.add_argument("--levels", type=int, nargs="+", required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    head = ["model", "layers", "chosen by", "dropped", "held-out ppl", "Q4_K_M size",
            f"turn acc (seed {a.seed})", "sessions", "calls matched"]
    rows = [row("4B, not pruned (baseline)", str(LAYERS), "-", "-", "-", "2.32 GiB",
                BASELINE_SEED0 if a.seed == 0 else None)]
    for n in a.levels:
        info_f = Path(a.out_dir) / f"prune{n}_info.json"
        info = json.loads(info_f.read_text()) if info_f.exists() else {}
        ppl = "-"
        if info.get("ppl_before") is not None and info.get("ppl_after") is not None:
            ppl = f"{info['ppl_before']:.3f} -> {info['ppl_after']:.3f}"
        gguf = Path(a.models) / f"{a.prefix}-prune{n}-q4_k_m.gguf"
        size = f"{gguf.stat().st_size / 2**30:.2f} GiB" if gguf.exists() else "-"
        sc_f = Path(a.scores) / f"gpu_{a.prefix}_q4_k_m_traces_prune{n}_filt_test_seed{a.seed}" / "bfcl_scores.json"
        sc = json.loads(sc_f.read_text()) if sc_f.exists() else None
        rows.append(row(f"pruned {n} ({100 * n / LAYERS:.0f}% of layers), no repair", str(LAYERS - n),
                        info.get("method", "-"), str(info.get("dropped", "-")), ppl, size, sc))

    print(f"# Task 6 pruning sweep (test split, seed {a.seed}, filter + prompt caching, -fa off)\n")
    print("| " + " | ".join(head) + " |")
    print("|" + "|".join("---" for _ in head) + "|")
    for r in rows:
        print("| " + " | ".join(r) + " |")
    print(f"\nBaseline over 3 seeds: {BASELINE_MEAN}. One seed varies by about ±0.013 per turn, so a "
          "level within ~0.03 of the baseline row has not clearly lost accuracy.")
    print("Expected Pi decode gain is at most about the share of layers removed (decode is memory-bound); "
          "measure it with scripts/pi_bench_pruned.sh.")


if __name__ == "__main__":
    main()
