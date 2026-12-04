"""Tables of the quantization study: results/quant/SUMMARY.md and summary.json.

  python3 -m quant.summarize_quant <output folder>     # the folder holding results/ and artifacts/
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from quant import config  # noqa: E402

OVERHEAD_MIB = 150  # compute buffers and runtime, from the BF16 memory breakdown (about 76 to 150 MiB)


def load_json(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def load_jsonl(path: Path) -> list:
    return [json.loads(line) for line in open(path, encoding = "utf-8") if line.strip()] if path.exists() else []


def mean_sd(values: list) -> str:
    values = [value for value in values if value is not None]
    if not values:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.3f}"
    return f"{statistics.mean(values):.3f} ± {statistics.stdev(values):.3f}"


def fmt(value, digits: int = 4) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def table(header: list, rows: list) -> list:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return lines


def harness_rows(results: Path) -> dict:
    """Per configuration: one dict per seed with the metrics the spec asks for."""
    by_config = {}
    for run_dir in sorted((results / "harness").glob("*_seed*")):
        if ".partial." in run_dir.name or not (run_dir / "bfcl_scores.json").exists():
            continue
        config_name, seed = run_dir.name.rsplit("_seed", 1)
        scores = load_json(run_dir / "bfcl_scores.json")
        sessions = load_jsonl(run_dir / "sessions.jsonl")
        requests = load_jsonl(run_dir / "requests.jsonl")
        n_calls = sum(session["n_calls"] for session in sessions)
        early = [session for session in sessions if session["task"] in config.EARLY_DETAIL_TASKS]
        official = {row["task"]: row for row in load_jsonl(run_dir / "official_scores.jsonl")}
        early_pass = sum(bool(official.get(session["task"], {}).get("official_session_success")) for session in early)
        decode_tokens = [request.get("decode_tokens") for request in requests if request.get("decode_tokens")]
        decode_ms = sum(request.get("decode_ms") or 0 for request in requests)
        row = {
            "seed": int(seed),
            "official_session_success": scores.get("official_session_success_rate"),
            "official_per_turn_accuracy": scores.get("official_per_turn_accuracy"),
            "harness_per_turn_accuracy": scores.get("harness_per_turn_accuracy"),
            "call_recall": scores.get("tool_calls", {}).get("call_recall"),
            "call_precision": scores.get("tool_calls", {}).get("call_precision"),
            "call_validity": (sum(session["n_calls_valid"] for session in sessions) / n_calls) if n_calls else None,
            "early_detail_pass": early_pass,
            "early_detail_total": len(early),
            "aborted_sessions": sum(bool(session.get("aborted")) for session in sessions),
            "decode_tokens_per_request": statistics.mean(decode_tokens) if decode_tokens else None,
            "decode_tokens_per_s_host": (sum(decode_tokens) / (decode_ms / 1000)) if decode_ms else None,
            "session_wall_min_total": sum(session["session_wall_ms"] for session in sessions) / 60000,
            "max_context_tokens": max((session["max_context_tokens"] for session in sessions), default = None),
        }
        run_info = load_json(run_dir / "quant_run.json") or {}
        row["config"] = run_info.get("config", {})
        row["model_file"] = run_info.get("model_file")
        by_config.setdefault(config_name, []).append(row)
    return by_config


def model_mib(results: Path, model_file: str | None) -> float | None:
    if not model_file:
        return None
    info = load_json(results / "models" / (Path(model_file).stem + ".json"))
    if info and info.get("size_mib"):
        return info["size_mib"]
    return None


def write_summary(out_dir: Path) -> Path:
    out_dir = Path(out_dir)
    results = out_dir / "results" / "quant"
    artifacts = out_dir / "artifacts"
    lines = ["# Quantization study: Qwen3-1.7B (Task 5)", ""]
    summary = {}

    build = load_json(artifacts / "llama_build_info.json")
    corpus = load_json(artifacts / "corpus_stats.json")
    lines.append(f"llama.cpp `{config.LLAMA_COMMIT[:9]}` (same commit as the Pi). Host runs on Kaggle GPU; "
                 "the numbers below are accuracy and quality only, speed and memory are measured on the Pi.")
    if build:
        lines.append(f"Build: `{build.get('version', '').splitlines()[0] if build.get('version') else ''}`, "
                     f"FlashAttention K-V pairs {build.get('fa_kv_pairs')}.")
    if corpus:
        lines.append(f"Calibration traces: {len(corpus['calib_tasks'])} trace-split tasks, "
                     f"{corpus['calib_chars']:,} characters; held-out evaluation traces: {corpus['eval_tasks']} "
                     f"({corpus['eval_chars']:,} characters); renderer {corpus['renderer']}.")
    for variant in ("traces", "generic"):
        meta = load_json(artifacts / f"imatrix_{variant}.json")
        if meta:
            lines.append(f"Importance matrix `{variant}`: {meta['chunks']} chunks of 512 tokens from "
                         f"`{meta['calib_file']}`.")
    lines.append("")

    # weight sweep
    sweep = [load_json(path) for path in sorted((results / "kld").glob("*.json"))
             if not path.name.startswith(("kv_", "base_"))]
    sweep = [row for row in sweep if row and "trace_eval" in row]
    summary["sweep"] = sweep
    if sweep:
        lines.extend(["## 1. Weight formats against F16 (KL divergence, lower is better)", "",
                      "KLD = mean KL divergence of the next-token distribution from the F16 model; top-1 = "
                      "share of tokens where both pick the same top token. Trace text = held-out trace-split "
                      "sessions; generic = WikiText-2 test.", ""])
        rows = []
        for row in sorted(sweep, key = lambda item: -(item.get("size_mib") or 0)):
            trace, wiki = row["trace_eval"], row.get("wiki_eval", {})
            rows.append([row["format"], row["imatrix"], fmt(row.get("size_mib"), 1), fmt(row.get("bpw"), 2),
                         fmt(trace.get("kld_mean")), fmt(trace.get("kld_p99")), fmt(trace.get("same_top_p_pct"), 2),
                         fmt(wiki.get("kld_mean")), fmt(wiki.get("same_top_p_pct"), 2)])
        lines.extend(table(["Format", "imatrix", "MiB", "BPW", "KLD traces", "KLD p99 traces", "top-1 % traces",
                            "KLD generic", "top-1 % generic"], rows))
        lines.append("")

        lines.extend(["## 2. Importance matrix: own traces against generic text", "",
                      "Same format, same number of 512-token chunks; only the calibration text differs.", ""])
        rows = []
        by_key = {(row["format"], row["imatrix"]): row for row in sweep}
        for format_name in config.SWEEP_FORMATS:
            cells = [format_name]
            for set_name in ("trace_eval", "wiki_eval"):
                for variant in config.IMATRIX_VARIANTS:
                    row = by_key.get((format_name, variant))
                    cells.append(fmt(row[set_name]["kld_mean"]) if row and set_name in row else "n/a")
            if len(cells) > 1 and any(cell != "n/a" for cell in cells[1:]):
                rows.append(cells)
        lines.extend(table(["Format", "traces text: none", "generic", "traces", "generic text: none", "generic",
                            "traces"], rows))
        lines.append("")

    # sensitivity and recipe
    sensitivity = [load_json(path) for path in sorted((results / "sensitivity").glob("*.json"))]
    recipe = load_json(artifacts / "recipe_mixed.json")
    summary["sensitivity"] = sensitivity
    summary["recipe"] = recipe
    if sensitivity and recipe:
        ranking = {item["candidate"]: item for item in recipe.get("ranking", [])}
        lines.extend(["## 3. Sensitivity: one tensor group raised from Q4_K_M to Q8_0", "",
                      f"Base: Q4_K_M with the `{recipe['imatrix']}` importance matrix, {recipe['base_mib']:.1f} MiB.", ""])
        rows = []
        for row in sorted(sensitivity, key = lambda item: -(ranking.get(item["candidate"], {}).get("drop_per_mib", -1))):
            rank = ranking.get(row["candidate"], {})
            rows.append([row["candidate"], fmt(row.get("size_mib"), 1), fmt(row.get("kld_mean")),
                         fmt(rank.get("kld_drop")), fmt(rank.get("added_mib"), 1),
                         fmt(rank.get("drop_per_mib"), 6), "yes" if row["candidate"] in recipe["chosen"] else ""])
        lines.extend(table(["Group", "MiB", "KLD traces", "KLD drop", "MiB added", "drop per MiB", "in recipe"], rows))
        mixed = load_json(results / "kld" / "mixed.json")
        q5 = load_json(results / "kld" / f"q5_k_m-{recipe['imatrix']}.json")
        q4 = load_json(results / "kld" / f"q4_k_m-{recipe['imatrix']}.json")
        lines.extend(["", f"Recipe (budget = uniform Q5_K_M size, {recipe['budget_total_mib']:.1f} MiB): "
                      f"`{', '.join(recipe['chosen']) or 'none'}`. Tensor-type file: "
                      "`artifacts/recipe_mixed_tensor_types.txt`.", ""])
        rows = []
        for label, row in (("Q4_K_M", q4), ("mixed", mixed), ("Q5_K_M", q5)):
            if row:
                rows.append([label, fmt(row.get("size_mib"), 1), fmt(row["trace_eval"].get("kld_mean")),
                             fmt(row["trace_eval"].get("same_top_p_pct"), 2), fmt(row.get("wiki_eval", {}).get("kld_mean"))])
        lines.extend(table(["Model", "MiB", "KLD traces", "top-1 % traces", "KLD generic"], rows))
        lines.append("")

    # KV cache
    kv_rows = [load_json(path) for path in sorted((results / "kld").glob("kv_*.json"))]
    summary["kv"] = kv_rows
    if kv_rows:
        lines.extend(["## 4. KV cache types at long context (8k-token windows of held-out traces)", "",
                      "Reference: F16 weights with an F16 cache. Cache size from 2 x L x Hkv x dh x bytes (28 x 8 x 128).", ""])
        rows = []
        for row in sorted(kv_rows, key = lambda item: (item["weights"], -item["kv_bytes_per_token"])):
            per_token = row["kv_bytes_per_token"]
            long_result = row["trace_long"]
            rows.append([row["weights"], f"{row['cache_type_k']}/{row['cache_type_v']}", f"{per_token / 1024:.1f}",
                         f"{per_token * 16384 / 2 ** 30:.2f}", f"{per_token * 32768 / 2 ** 30:.2f}",
                         fmt(long_result.get("kld_mean")), fmt(long_result.get("kld_p99")),
                         fmt(long_result.get("same_top_p_pct"), 2)])
        lines.extend(table(["Weights", "K/V", "KiB/token", "GiB at 16k", "GiB at 32k", "KLD", "KLD p99", "top-1 %"], rows))
        lines.append("")

    # harness
    by_config = harness_rows(results)
    summary["harness"] = by_config
    if by_config:
        lines.extend(["## 5. Task metrics on the test split (18 tasks, thinking on, mean ± sd over seeds)", "",
                      "Early detail = sessions passed of the three early-detail long tasks (a1_1, a1_4, a1_6), "
                      "summed over seeds. Aborted = sessions stopped by the server, almost always a request "
                      "longer than the context.", ""])
        order = [harness_config.name for harness_config in config.harness_configs(
            config.Settings(out_dir = out_dir, work_dir = out_dir, run_4b = True))]
        names = sorted(by_config, key = lambda name: order.index(name) if name in order else 99)
        rows = []
        for name in names:
            runs = by_config[name]
            rows.append([name, len(runs), mean_sd([run["official_session_success"] for run in runs]),
                         mean_sd([run["official_per_turn_accuracy"] for run in runs]),
                         mean_sd([run["call_recall"] for run in runs]), mean_sd([run["call_precision"] for run in runs]),
                         mean_sd([run["call_validity"] for run in runs]),
                         f"{sum(run['early_detail_pass'] for run in runs)}/{sum(run['early_detail_total'] for run in runs)}",
                         sum(run["aborted_sessions"] for run in runs),
                         mean_sd([run["decode_tokens_per_request"] for run in runs])])
        lines.extend(table(["Config", "seeds", "Session success", "Per-turn acc.", "Call recall", "Call precision",
                            "Call validity", "Early detail", "Aborted", "Decode tokens / request"], rows))
        lines.extend(["", "### Memory on the Pi implied by each configuration (estimate; measure with "
                      "quant/pi_quant_bench.sh)", ""])
        rows = []
        for name in names:
            run = by_config[name][0]
            harness_config = run["config"]
            weights = model_mib(results, run["model_file"])
            if weights is None and run["model_file"] and "f16" in run["model_file"]:
                weights = 3871.0  # F16 GGUF, same size as the BF16 file (README memory breakdown)
            kv = config.kv_bytes_per_token(config.PREFIX_4B if name.startswith("4b-") else config.PREFIX_1P7B,
                                           harness_config.get("cache_type_k", "f16"),
                                           harness_config.get("cache_type_v", "f16")) * harness_config.get("ctx", 16384) / 2 ** 20
            total = (weights or 0) + kv + OVERHEAD_MIB
            rows.append([name, fmt(weights, 0), harness_config.get("ctx"), fmt(kv, 0), fmt(total, 0) if weights else "n/a"])
        lines.extend(table(["Config", "Weights MiB", "Context", "KV MiB", "Total MiB"], rows))
        lines.append("")

    jobs = load_jsonl(results / "jobs.jsonl")
    final_status = {}
    for record in jobs:
        final_status[record["name"]] = record
    problems = [record for record in final_status.values() if record["status"] in ("failed", "skipped")]
    if problems:
        lines.extend(["## Jobs not completed", ""])
        lines.extend(f"- `{record['name']}`: {record['status']}, {(record.get('error') or '').splitlines()[0][:200] if record.get('error') else ''}"
                     for record in problems)
        lines.append("")

    path = results / "SUMMARY.md"
    path.write_text("\n".join(lines) + "\n", encoding = "utf-8")
    (results / "summary.json").write_text(json.dumps(summary, indent = 2, default = str))
    return path


if __name__ == "__main__":
    print(write_summary(Path(sys.argv[1] if len(sys.argv) > 1 else "outputs/quant_out")).read_text())
