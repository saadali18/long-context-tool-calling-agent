"""Mixed-precision recipe from the sensitivity study.

Each candidate raises one group of tensors (one tensor type in every layer, one whole layer,
or the token embedding) from the base format to a higher type. The study measured, for each
candidate alone, the KL-divergence drop and the size added. The recipe takes candidates in
order of KL drop per MiB until the size budget is used, then the combined file is measured
(the drops are not assumed to add up).
"""

from __future__ import annotations


def candidate_overrides(candidate: str, upgrade_type: str) -> dict:
    """llama-quantize options for one candidate: tensor-type patterns and token embedding type.

    Patterns are regular expressions matched against tensor names such as blk.5.attn_v.weight
    (first match wins, src/llama-quant.cpp)."""
    if candidate == "token_embd":
        return {"patterns": [], "token_embedding_type": upgrade_type}
    if candidate.startswith("layer_"):
        layer = int(candidate.split("_", 1)[1])
        return {"patterns": [f"blk\\.{layer}\\.={upgrade_type}"], "token_embedding_type": None}
    return {"patterns": [f"{candidate}={upgrade_type}"], "token_embedding_type": None}


def rank_candidates(base_kld: float, base_mib: float, measurements: dict) -> list:
    """Candidates with a positive KL drop, best drop per MiB first.

    measurements: {candidate: {"kld_mean": float, "size_mib": float}}"""
    ranked = []
    for candidate, values in measurements.items():
        kld = values.get("kld_mean")
        size = values.get("size_mib")
        if kld is None or size is None:
            continue
        drop = base_kld - kld
        added = max(size - base_mib, 1e-3)
        if drop <= 0:
            continue
        ranked.append({"candidate": candidate, "kld_drop": drop, "added_mib": added,
                       "drop_per_mib": drop / added})
    ranked.sort(key = lambda item: item["drop_per_mib"], reverse = True)
    return ranked


def select(ranked: list, budget_mib: float) -> list:
    """Greedy pick under a size budget. Sizes of overlapping candidates (a type and a layer
    share tensors) are added in full, so the estimate is conservative."""
    chosen = []
    used = 0
    for item in ranked:
        if used + item["added_mib"] <= budget_mib:
            chosen.append(item["candidate"])
            used = used + item["added_mib"]
    return chosen


def recipe_options(chosen: list, upgrade_type: str) -> dict:
    """Merged llama-quantize options for the chosen candidates."""
    patterns = []
    token_embedding_type = None
    for candidate in chosen:
        options = candidate_overrides(candidate, upgrade_type)
        patterns.extend(options["patterns"])
        if options["token_embedding_type"]:
            token_embedding_type = options["token_embedding_type"]
    return {"patterns": patterns, "token_embedding_type": token_embedding_type}
