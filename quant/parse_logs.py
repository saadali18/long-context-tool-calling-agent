"""Parsers for llama.cpp tool output (llama-perplexity, llama-quantize, llama-imatrix)."""

from __future__ import annotations

import re

_NUMBER = r"([-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)"

# Line labels printed by llama-perplexity --kl-divergence (tools/perplexity/perplexity.cpp)
_KLD_FIELDS = {
    "ppl_q": r"Mean PPL\(Q\)\s*:",
    "ppl_base": r"Mean PPL\(base\)\s*:",
    "ln_ppl_ratio": r"Mean ln\(PPL\(Q\)/PPL\(base\)\)\s*:",
    "kld_mean": r"Mean\s+KLD\s*:",
    "kld_max": r"Maximum KLD\s*:",
    "kld_p99_9": r"99\.9%\s+KLD\s*:",
    "kld_p99": r"99\.0%\s+KLD\s*:",
    "kld_median": r"Median\s+KLD\s*:",
    "rms_dp_pct": r"RMS Δp\s*:",
    "same_top_p_pct": r"Same top p\s*:",
}


def parse_kld(text: str) -> dict:
    """Summary block of a KL-divergence run. Missing fields are left out."""
    result = {}
    for key, label in _KLD_FIELDS.items():
        match = re.search(label + r"\s*" + _NUMBER + r"(?:\s*±\s*" + _NUMBER + r")?", text)
        if match:
            result[key] = float(match.group(1))
            if match.group(2) is not None:
                result[key + "_unc"] = float(match.group(2))
    return result


def parse_final_ppl(text: str) -> float | None:
    """'Final estimate: PPL = 12.3456 +/- 0.1' from a perplexity or base-logits run."""
    match = re.search(r"Final estimate:\s*PPL\s*=\s*" + _NUMBER, text)
    return float(match.group(1)) if match else None


def parse_quant_size(text: str) -> tuple:
    """(MiB, bits per weight) from llama-quantize's 'quant size = ... MiB (... BPW)'."""
    match = re.search(r"quant size\s*=\s*" + _NUMBER + r"\s*MiB\s*\(" + _NUMBER + r"\s*BPW\)", text)
    if not match:
        return None, None
    return float(match.group(1)), float(match.group(2))


def parse_imatrix_chunks(text: str) -> int | None:
    """Number of chunks llama-imatrix processed ('computing over N chunks')."""
    match = re.search(r"computing over\s+(\d+)\s+chunks", text)
    return int(match.group(1)) if match else None


def parse_harness_progress(text: str) -> str | None:
    """Last 'N/M task_id' line printed by harness.run, for the heartbeat."""
    matches = re.findall(r"\]\s+(\d+)/(\d+)\s+(\S+)", text)
    if not matches:
        return None
    done, total, task = matches[-1]
    return f"task {done}/{total} {task}"
