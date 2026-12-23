"""Task 6: structured pruning of whole decoder layers (depth pruning), before a repair fine-tune.

Score the decoder layers by how much they change the hidden state, drop the N that matter least, and save a
normal (just shallower) HF model. The result is a plain Qwen3 with fewer layers, so it converts to GGUF and
runs in llama.cpp without any graph change.

Two ways to choose the layers (--method):
  bi     Block influence, one layer at a time (ShortGPT, Men et al. 2024):
           BI_i = mean over tokens of (1 - cos(x_i, x_{i+1})), x_i = the input of layer i.
         The N layers with the lowest BI are dropped. Layers are scored separately, so it ignores how
         neighbouring layers interact.
  block  One run of N consecutive layers (Gromov et al. 2024, "The Unreasonable Ineffectiveness of the
         Deeper Layers"): for each start l, d(l) = mean over tokens of arccos(cos(x_l, x_{l+N})) / pi,
         the angle between the hidden state before and after the block. The block with the smallest
         angle is dropped.
  auto   (default) Build both candidates, measure the perplexity of each pruned model on held-out
         tokens, keep the lower one. Both candidates and their perplexities go into prune_info.json.

Which tokens are scored:
  --score-data train.jsonl   (preferred) chat examples from lora.build_sft_data, rendered with the
                             model's own template; only the model's answer tokens (thinking + tool calls)
                             count. Tool outputs and prompts, which are most of the text, are ignored.
  --calib calib_traces.txt   (fallback, the original behaviour) plain text in fixed chunks, all tokens.
Held-out perplexity: --val-data val.jsonl (answer tokens) or the calibration chunks after the scoring ones.
Never pass test-split data here.

  python3 -m lora.prune_layers --model ~/models/Qwen3-4B --out ~/models/Qwen3-4B-prune4 --n 4 \
      --score-data outputs/lora/data/lora_qwen3-4b/train.jsonl \
      --val-data outputs/lora/data/lora_qwen3-4b/val.jsonl

Writes <out>/prune_info.json: per-layer BI, block angles, both candidates, the chosen layers, and the
held-out perplexity before and after.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import time
from pathlib import Path

import torch


# ---------------------------------------------------------------------------------------------- data

def text_batches(tok, text: str, seq: int, n: int, offset: int = 0) -> list[tuple[torch.Tensor, int]]:
    """Fixed-size chunks of plain text. Each item: (ids [1, seq], first scored position = 0)."""
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids[0]
    out = []
    for k in range(offset, offset + n):
        s = k * seq
        if s + seq > len(ids):
            break
        out.append((ids[s:s + seq].unsqueeze(0), 0))
    return out


def chat_batches(tok, path: str, n: int, max_len: int, seed: int = 0) -> list[tuple[torch.Tensor, int]]:
    """Chat examples rendered as at inference. Each item: (ids [1, T], n_prompt); positions >= n_prompt
    are the model's own answer tokens."""
    from lora.train_lora import render
    exs = [json.loads(l) for l in Path(path).open(encoding="utf-8") if l.strip()]
    random.Random(seed).shuffle(exs)
    out = []
    for ex in exs:
        p, t = render(tok, ex)
        if len(p) + len(t) > max_len:
            continue
        out.append((torch.tensor([p + t]), len(p)))
        if len(out) >= n:
            break
    return out


# ------------------------------------------------------------------------------------------ scoring

def decoder_layers(model):
    return model.model.layers


@torch.no_grad()
def layer_states(model, batches, device):
    """Yield, per batch, the residual stream at every layer boundary at the scored positions:
    a list of L+1 tensors [M, hidden] (fp32): x_0 .. x_{L-1} are the layer inputs, x_L the last output
    (before the final norm)."""
    layers = decoder_layers(model)
    L = len(layers)
    for ids, start in batches:
        states: list[torch.Tensor | None] = [None] * (L + 1)
        hooks = []

        def pre(i):
            def f(_mod, args, kwargs):
                x = args[0] if args else kwargs["hidden_states"]
                states[i] = x[0, start:].float()
            return f

        def post_last(_mod, _args, _kwargs, out):
            y = out[0] if isinstance(out, (tuple, list)) else out
            states[L] = y[0, start:].float()

        for i, layer in enumerate(layers):
            hooks.append(layer.register_forward_pre_hook(pre(i), with_kwargs=True))
        hooks.append(layers[L - 1].register_forward_hook(post_last, with_kwargs=True))
        try:
            model.model(input_ids=ids.to(device), use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        yield states


@torch.no_grad()
def score_layers(model, batches, device, n: int) -> tuple[list[float], list[float]]:
    """Per-layer block influence (length L) and, for blocks of n layers, the mean angular distance for
    every start l (length L - n + 1)."""
    L = len(decoder_layers(model))
    bi_sum = [0.0] * L
    ang_sum = [0.0] * (L - n + 1)
    count = 0
    for st in layer_states(model, batches, device):
        m = st[0].shape[0]
        for i in range(L):
            bi_sum[i] += (1 - torch.nn.functional.cosine_similarity(st[i], st[i + 1], dim=-1)).sum().item()
        for l in range(L - n + 1):
            c = torch.nn.functional.cosine_similarity(st[l], st[l + n], dim=-1).clamp(-1, 1)
            ang_sum[l] += (torch.arccos(c) / math.pi).sum().item()
        count += m
    count = max(count, 1)
    return [s / count for s in bi_sum], [s / count for s in ang_sum]


@torch.no_grad()
def perplexity(model, batches, device) -> float:
    """exp(mean NLL) of the scored tokens: positions >= start are predicted from the position before.
    Logits only where needed, so long chat examples do not build a T x vocab tensor."""
    nll, n = 0.0, 0
    for ids, start in batches:
        ids = ids.to(device)
        s = max(start, 1)
        hidden = model.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        logits = model.lm_head(hidden[s - 1: ids.shape[1] - 1]).float()
        labels = ids[0, s:]
        nll += torch.nn.functional.cross_entropy(logits, labels, reduction="sum").item()
        n += labels.numel()
    return math.exp(nll / max(n, 1))


# ------------------------------------------------------------------------------------------ pruning

def _set_layers(model, keep_modules, keep_types=None) -> None:
    model.model.layers = torch.nn.ModuleList(keep_modules)
    for new_idx, layer in enumerate(keep_modules):
        if hasattr(layer, "self_attn") and hasattr(layer.self_attn, "layer_idx"):
            layer.self_attn.layer_idx = new_idx
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_idx
    cfg = model.config
    cfg.num_hidden_layers = len(keep_modules)
    if keep_types is not None:
        cfg.layer_types = keep_types
    mwl = getattr(cfg, "max_window_layers", None)
    if isinstance(mwl, int) and mwl > len(keep_modules):
        cfg.max_window_layers = len(keep_modules)


def drop_layers(model, drop: list[int]) -> None:
    """Remove layers in place and renumber the rest, so the KV cache indexes them correctly."""
    d = set(drop)
    layers = list(decoder_layers(model))
    lt = getattr(model.config, "layer_types", None)
    keep_types = [t for i, t in enumerate(lt) if i not in d] if isinstance(lt, list) and len(lt) == len(layers) \
        else None
    _set_layers(model, [l for i, l in enumerate(layers) if i not in d], keep_types)


@contextlib.contextmanager
def without_layers(model, drop: list[int]):
    """Temporarily drop layers (for measuring a candidate), then restore the model exactly."""
    layers = list(decoder_layers(model))
    cfg = model.config
    saved = (cfg.num_hidden_layers, getattr(cfg, "layer_types", None), getattr(cfg, "max_window_layers", None))
    drop_layers(model, drop)
    try:
        yield
    finally:
        _set_layers(model, layers, saved[1])
        cfg.num_hidden_layers = saved[0]
        if saved[2] is not None:
            cfg.max_window_layers = saved[2]


def choose_bi(scores: list[float], n: int, protect_first: int, protect_last: int) -> list[int]:
    L = len(scores)
    allowed = [i for i in range(L) if protect_first <= i < L - protect_last]
    if n > len(allowed):
        raise SystemExit(f"cannot drop {n} of {len(allowed)} unprotected layers")
    return sorted(sorted(allowed, key=lambda i: scores[i])[:n])


def choose_block(angles: list[float], n: int, L: int, protect_first: int, protect_last: int) -> list[int]:
    starts = [l for l in range(len(angles)) if l >= protect_first and l + n <= L - protect_last]
    if not starts:
        raise SystemExit(f"no block of {n} layers fits between the protected ends")
    best = min(starts, key=lambda l: angles[l])
    return list(range(best, best + n))


# --------------------------------------------------------------------------------------------- main

def auto_dtype(device: str) -> torch.dtype:
    if device.startswith("cuda"):
        return torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    return torch.float32


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF model folder (e.g. ~/models/Qwen3-4B)")
    ap.add_argument("--out", required=True, help="where to save the pruned HF model")
    ap.add_argument("--n", type=int, default=4, help="number of decoder layers to drop")
    ap.add_argument("--method", choices=["bi", "block", "auto"], default="auto")
    ap.add_argument("--score-data", help="train.jsonl from lora.build_sft_data: score on answer tokens only")
    ap.add_argument("--val-data", help="val.jsonl: held-out answer tokens for the perplexity checks")
    ap.add_argument("--calib", default="quant/artifacts/calib_traces.txt",
                    help="plain-text fallback when --score-data is not given (dev tasks only)")
    ap.add_argument("--seq", type=int, default=512, help="tokens per text chunk (text mode)")
    ap.add_argument("--samples", type=int, default=64, help="chunks or chat examples used to score the layers")
    ap.add_argument("--ppl-samples", type=int, default=16, help="held-out chunks or examples for perplexity")
    ap.add_argument("--max-len", type=int, default=8192, help="skip chat examples longer than this")
    ap.add_argument("--protect-first", type=int, default=1)
    ap.add_argument("--protect-last", type=int, default=1)
    ap.add_argument("--drop", help="comma-separated layer ids to drop instead of choosing")
    ap.add_argument("--dtype", default="auto", choices=["auto", "bfloat16", "float16", "float32"],
                    help="auto: bf16 on GPUs with native bf16, fp16 on older GPUs (T4, P100), fp32 on CPU")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)

    from transformers import AutoModelForCausalLM, AutoTokenizer

    t0 = time.time()
    dtype = auto_dtype(a.device) if a.dtype == "auto" else getattr(torch, a.dtype)
    tok = AutoTokenizer.from_pretrained(a.model)
    if a.device.startswith("cuda"):
        # Same fix as training (train_lora.prefer_memory_efficient_attention): without it, SDPA on a T4 falls
        # back to the kernel that builds the full T x T attention matrix and runs out of memory on 8k examples.
        from lora.train_lora import prefer_memory_efficient_attention
        print("attention:", prefer_memory_efficient_attention(), flush=True)
    try:
        model = AutoModelForCausalLM.from_pretrained(a.model, dtype=dtype, attn_implementation="sdpa",
                                                     low_cpu_mem_usage=True)
    except TypeError:  # transformers < 4.56 spells it torch_dtype
        model = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=dtype, attn_implementation="sdpa",
                                                     low_cpu_mem_usage=True)
    model.to(a.device).eval()
    L = len(decoder_layers(model))

    if a.score_data:
        mode = "answer tokens of chat examples"
        score_b = chat_batches(tok, a.score_data, a.samples, a.max_len, a.seed)
        ppl_b = chat_batches(tok, a.val_data, a.ppl_samples, a.max_len, a.seed) if a.val_data else []
    else:
        mode = "plain text chunks"
        text = Path(a.calib).read_text()
        score_b = text_batches(tok, text, a.seq, a.samples)
        ppl_b = text_batches(tok, text, a.seq, a.ppl_samples, offset=a.samples)  # not used for scoring
    if not score_b:
        raise SystemExit("no scoring data (text too short, or every chat example longer than --max-len)")
    n_tok = sum(ids.shape[1] - s for ids, s in score_b)
    print(f"{L} layers, dtype {dtype}; scoring on {len(score_b)} {mode} ({n_tok} tokens), "
          f"perplexity on {len(ppl_b)} held-out items", flush=True)

    bi, ang = score_layers(model, score_b, a.device, a.n)
    print("lowest block influence:", ", ".join(f"{i}:{bi[i]:.4f}" for i in sorted(range(L), key=lambda i: bi[i])[:8]))
    cands: dict[str, list[int]] = {}
    if a.drop:
        cands["given"] = sorted(int(x) for x in a.drop.split(","))
    else:
        if a.method in ("bi", "auto"):
            cands["bi"] = choose_bi(bi, a.n, a.protect_first, a.protect_last)
        if a.method in ("block", "auto"):
            cands["block"] = choose_block(ang, a.n, L, a.protect_first, a.protect_last)

    ppl_before = perplexity(model, ppl_b, a.device) if ppl_b else None
    cand_ppl: dict[str, float | None] = {}
    for name, drop in cands.items():
        if ppl_b and len(cands) > 1:
            with without_layers(model, drop):
                cand_ppl[name] = perplexity(model, ppl_b, a.device)
        else:
            cand_ppl[name] = None
        print(f"candidate {name}: drop {drop}" + (f", held-out perplexity {cand_ppl[name]:.3f}"
                                                   if cand_ppl[name] is not None else ""), flush=True)
    if len(cands) > 1 and not ppl_b:
        print("no held-out data for choosing between candidates: keeping 'bi'")
    chosen = min(cands, key=lambda k: cand_ppl[k]) if all(v is not None for v in cand_ppl.values()) \
        else next(iter(cands))
    drop = cands[chosen]

    drop_layers(model, drop)
    ppl_after = cand_ppl.get(chosen) or (perplexity(model, ppl_b, a.device) if ppl_b else None)
    print(f"chosen: {chosen}, dropping layers {drop}")
    if ppl_b:
        print(f"held-out perplexity: {ppl_before:.3f} -> {ppl_after:.3f}")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out, safe_serialization=True)
    tok.save_pretrained(out)
    for extra in ("generation_config.json",):  # keep the sampling defaults if the source has them
        src = Path(a.model) / extra
        if src.is_file() and not (out / extra).exists():
            (out / extra).write_text(src.read_text())
    info = {"source": str(a.model), "layers_before": L, "layers_after": L - len(drop), "dropped": drop,
            "method": chosen, "scored_on": mode, "score_data": a.score_data or a.calib,
            "val_data": a.val_data, "scored_items": len(score_b), "scored_tokens": n_tok,
            "candidates": {k: {"dropped": v, "ppl": cand_ppl[k]} for k, v in cands.items()},
            "block_influence": {str(i): round(s, 6) for i, s in enumerate(bi)},
            "block_angle_n": a.n, "block_angle": {str(i): round(s, 6) for i, s in enumerate(ang)},
            "ppl_before": ppl_before, "ppl_after": ppl_after, "ppl_items": len(ppl_b),
            "dtype": str(dtype), "seconds": round(time.time() - t0, 1)}
    info["scores"] = info["block_influence"]  # name used by the first version
    (out / "prune_info.json").write_text(json.dumps(info, indent=2))
    print(f"-> {out} ({L} -> {L - len(drop)} layers), prune_info.json written")


if __name__ == "__main__":
    main()
