"""Step 3: train a LoRA adapter on Qwen3-1.7B (original HF weights, BF16) on one GPU.

Each example is rendered with the model's own chat template, the same one llama-server
uses with --jinja:
  prompt = template(messages[:-1], tools, add_generation_prompt=True, enable_thinking=True)
  target = template(messages, tools)[len(prompt):]   ->  <think>...</think> + reply + tool calls + <|im_end|>
Loss is on the target tokens only. Logits are computed only at target positions, so a
16k-token example does not need a 16k x 151k logits tensor (about 10 GB in fp32).

  python3 -m lora.train_lora --model ~/models/Qwen3-1.7B --data data/lora --out runs/lora_r16

Distillation (--teacher): the loss becomes (1 - kd_alpha) * cross-entropy on the target tokens
+ kd_alpha * T^2 * KL(teacher || student) over the full vocabulary at the same positions, T = --kd-temp.
Used for Task 6: the pruned model (student) learns to match the full Qwen3-4B (teacher) token by token,
which carries far more signal per example than the correct next token alone. The teacher is frozen and
can sit on a second GPU (--teacher-device cuda:1, the default when two GPUs are visible).

Writes <out>/adapter/ (PEFT format), <out>/train_log.jsonl and <out>/config.json.
Batch size is 1 sequence (sequences are 2k-16k tokens); --grad-accum sets the
effective batch.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup

def dtype_kw(dtype) -> dict:
    """transformers >= 4.56 takes dtype=, older versions torch_dtype=."""
    import transformers
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    return {"dtype": dtype} if (major, minor) >= (4, 56) else {"torch_dtype": dtype}


def prefer_memory_efficient_attention() -> str:
    """Keep SDPA off its math kernel for grouped-query attention (Qwen3-4B: 32 query, 8 key/value heads).

    transformers passes enable_gqa=True to torch SDPA when there is no attention mask. On GPUs without
    flash attention (T4) the memory-efficient kernel may not take that, and SDPA silently falls back to
    the math kernel, which stores the full sequence x sequence score matrix: out of memory at a few
    thousand tokens. With use_gqa_in_sdpa returning False, transformers repeats the key/value heads first
    (a small copy) and SDPA can use the memory-efficient kernel. Same remedy as transformers PR #46960,
    which applies it only for head_dim > 256."""
    try:
        import transformers.integrations.sdpa_attention as sdpa
    except ImportError:
        return "transformers.integrations.sdpa_attention not found: attention left as is"
    if not hasattr(sdpa, "use_gqa_in_sdpa"):
        return "use_gqa_in_sdpa not found in this transformers: attention left as is"
    sdpa.use_gqa_in_sdpa = lambda *args, **kwargs: False
    return "grouped-query key/value heads repeated before SDPA (memory-efficient kernel)"


TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def render(tok, ex: dict) -> tuple[list[int], list[int]]:
    """Return (prompt_ids, target_ids) for one example."""
    msgs, tools = ex["messages"], ex["tools"]
    assert msgs[-1]["role"] == "assistant", ex["id"]
    prompt = tok.apply_chat_template(msgs[:-1], tools=tools, add_generation_prompt=True,
                                     enable_thinking=True, tokenize=False)
    full = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=False,
                                   enable_thinking=True, tokenize=False)
    if not full.startswith(prompt):
        raise ValueError(f"{ex['id']}: chat template is not prefix-stable; cannot locate the target")
    target = full[len(prompt):]
    if target.endswith("\n"):                # template adds '\n' after <|im_end|>; not generated
        target = target[:-1]
    if not target.startswith("<think>") or not target.endswith("<|im_end|>"):
        raise ValueError(f"{ex['id']}: unexpected target shape: {target[:40]!r} ... {target[-20:]!r}")
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    t_ids = tok(target, add_special_tokens=False)["input_ids"]
    return p_ids, t_ids


def load_split(path: Path, tok, max_len: int) -> tuple[list[dict], dict]:
    out, skipped = [], 0
    for line in path.open(encoding="utf-8"):
        if not line.strip():
            continue
        ex = json.loads(line)
        p, t = render(tok, ex)
        if len(p) + len(t) > max_len:
            skipped += 1
            continue
        out.append({"id": ex["id"], "ids": p + t, "n_prompt": len(p)})
    n_tok = sum(len(e["ids"]) for e in out)
    n_tgt = sum(len(e["ids"]) - e["n_prompt"] for e in out)
    return out, {"examples": len(out), "skipped_too_long": skipped, "tokens": n_tok, "target_tokens": n_tgt}


KD_CHUNK = 512   # target positions per KL chunk: bounds the extra (positions x vocab) fp32 tensors


@torch.no_grad()
def teacher_hidden(teacher, ex: dict, amp_dtype) -> torch.Tensor:
    """The teacher's final hidden states at the positions that predict the target tokens."""
    dev = next(teacher.parameters()).device
    ids = torch.tensor([ex["ids"]], device=dev)
    start = ex["n_prompt"]
    with torch.autocast(dev.type, dtype=amp_dtype, enabled=dev.type == "cuda"):
        hidden = teacher.model(input_ids=ids, use_cache=False).last_hidden_state[0]
    return hidden[start - 1: ids.shape[1] - 1]


def example_loss(model, ex: dict, device, amp_dtype, teacher=None, kd_temp: float = 1.0):
    """Summed cross-entropy over the target tokens, summed KL(teacher || student) at the same positions
    (0 without a teacher), and the number of target tokens."""
    ids = torch.tensor([ex["ids"]], device=device)
    base = model.get_base_model()                           # Qwen3ForCausalLM, LoRA layers injected
    start = ex["n_prompt"]
    with torch.autocast(device.type, dtype=amp_dtype, enabled=device.type == "cuda"):
        hidden = base.model(input_ids=ids, use_cache=False).last_hidden_state[0]
        # position i predicts token i+1: predictors of the target are start-1 .. len-2
        h = hidden[start - 1: ids.shape[1] - 1]
        logits = base.lm_head(h)
    logits = logits.float()
    labels = ids[0, start:]
    loss = F.cross_entropy(logits, labels, reduction="sum")
    kl = logits.new_zeros(())
    if teacher is not None:
        th = teacher_hidden(teacher, ex, amp_dtype)
        tdev = th.device
        for s in range(0, logits.shape[0], KD_CHUNK):
            with torch.no_grad(), torch.autocast(tdev.type, dtype=amp_dtype, enabled=tdev.type == "cuda"):
                t_logits = teacher.lm_head(th[s:s + KD_CHUNK])
            t_logp = F.log_softmax(t_logits.float() / kd_temp, dim=-1).to(device)
            s_logp = F.log_softmax(logits[s:s + KD_CHUNK] / kd_temp, dim=-1)
            kl = kl + F.kl_div(s_logp, t_logp, log_target=True, reduction="sum")
    return loss, kl, labels.numel()


def combine(ce: torch.Tensor, kl: torch.Tensor, kd_alpha: float, kd_temp: float, has_teacher: bool):
    if not has_teacher:
        return ce
    return (1 - kd_alpha) * ce + kd_alpha * kd_temp ** 2 * kl


@torch.no_grad()
def evaluate(model, data: list[dict], device, amp_dtype, teacher=None, kd_temp: float = 1.0):
    """Mean cross-entropy and mean KL per target token on the validation examples."""
    if not data:
        return float("nan"), float("nan")
    model.eval()
    ce, kl, n = 0.0, 0.0, 0
    for ex in data:
        c, k, m = example_loss(model, ex, device, amp_dtype, teacher, kd_temp)
        ce += c.item()
        kl += k.item()
        n += m
    model.train()
    return ce / max(n, 1), (kl / max(n, 1) if teacher is not None else float("nan"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="HF folder of Qwen/Qwen3-1.7B (original BF16 weights)")
    ap.add_argument("--data", required=True, help="folder with train.jsonl / val.jsonl from lora.build_sft_data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--grad-accum", type=int, default=8, help="sequences per optimizer step")
    ap.add_argument("--warmup-ratio", type=float, default=0.05)
    ap.add_argument("--max-len", type=int, default=16384, help="drop examples longer than this many tokens")
    ap.add_argument("--eval-every", type=int, default=25, help="optimizer steps between val-loss checks")
    ap.add_argument("--attn", default="sdpa", help="sdpa (default) or flash_attention_2 if installed")
    ap.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="auto",
                    help="compute dtype. auto: bf16 on GPUs with native bf16 (A100, L4, RTX 30xx/40xx), "
                         "fp16 + loss scaling otherwise (T4, V100)")
    ap.add_argument("--teacher", help="HF folder of the teacher (Task 6: the full Qwen3-4B); enables distillation")
    ap.add_argument("--teacher-device", help="default: cuda:1 when two GPUs are visible, else cuda:0")
    ap.add_argument("--kd-alpha", type=float, default=0.5, help="weight of the KL term (1 = distillation only)")
    ap.add_argument("--kd-temp", type=float, default=1.0, help="softmax temperature for the KL term")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--dry-run", action="store_true", help="render + tokenize only, print stats and one target")
    a = ap.parse_args(argv)

    random.seed(a.seed)
    torch.manual_seed(a.seed)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model)

    data_dir = Path(a.data)
    train, tr_stats = load_split(data_dir / "train.jsonl", tok, a.max_len)
    val, va_stats = load_split(data_dir / "val.jsonl", tok, a.max_len) if (data_dir / "val.jsonl").exists() \
        else ([], {})
    print(json.dumps({"train": tr_stats, "val": va_stats}, indent=2), flush=True)
    if not train:
        sys.exit("no training examples")
    if a.dry_run:
        ex = train[0]
        print("--- first target (decoded) ---")
        print(tok.decode(ex["ids"][ex["n_prompt"]:])[:3000])
        return

    if not torch.cuda.is_available():
        sys.exit("no CUDA GPU found")
    device = torch.device("cuda")
    native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    use = a.dtype if a.dtype != "auto" else ("bf16" if native_bf16 else "fp16")
    amp_dtype = torch.bfloat16 if use == "bf16" else torch.float16
    print(f"GPU {torch.cuda.get_device_name(0)}: computing in {use}", flush=True)
    if a.attn == "sdpa":
        print("attention:", prefer_memory_efficient_attention(), flush=True)
    model = AutoModelForCausalLM.from_pretrained(a.model, attn_implementation=a.attn, **dtype_kw(amp_dtype))
    model.to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(r=a.rank, lora_alpha=a.alpha, lora_dropout=a.dropout,
                                             target_modules=TARGET_MODULES, bias="none",
                                             task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    teacher = None
    if a.teacher:
        tdev = a.teacher_device or ("cuda:1" if torch.cuda.device_count() > 1 else "cuda:0")
        teacher = AutoModelForCausalLM.from_pretrained(a.teacher, attn_implementation=a.attn, **dtype_kw(amp_dtype))
        teacher.to(tdev).eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        if teacher.config.vocab_size != model.get_base_model().config.vocab_size:
            sys.exit("teacher and student vocabularies differ")
        print(f"distillation: teacher {a.teacher} on {tdev}, kd_alpha={a.kd_alpha}, kd_temp={a.kd_temp}",
              flush=True)

    params = [p for p in model.parameters() if p.requires_grad]
    for p in params:                       # LoRA weights in fp32; the frozen base stays 16-bit
        p.data = p.data.float()
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / a.grad_accum)
    total_steps = max(1, math.ceil(steps_per_epoch * a.epochs))
    sched = get_cosine_schedule_with_warmup(opt, int(a.warmup_ratio * total_steps), total_steps)

    cfg = vars(a) | {"compute_dtype": use, "train_stats": tr_stats, "val_stats": va_stats, "total_steps": total_steps,
                     "target_modules": TARGET_MODULES, "torch": torch.__version__,
                     "gpu": torch.cuda.get_device_name(0)}
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    log = (out / "train_log.jsonl").open("a", buffering=1)

    def val_record() -> dict:
        ce, kl = evaluate(model, val, device, amp_dtype, teacher, a.kd_temp)
        r = {"val_loss": ce}
        if teacher is not None:
            r["val_kl"] = kl
            r["val_objective"] = (1 - a.kd_alpha) * ce + a.kd_alpha * a.kd_temp ** 2 * kl
        return r

    def objective(r: dict) -> float:   # what adapter_best is chosen on: the training objective
        return r.get("val_objective", r["val_loss"])

    v0 = val_record()
    log.write(json.dumps({"step": 0, **v0}) + "\n")
    print("step 0 " + " ".join(f"{k}={v:.4f}" for k, v in v0.items()), flush=True)
    best = objective(v0)

    model.train()
    step, t0, bad_steps = 0, time.time(), 0
    order: list[dict] = []
    while step < total_steps:
        if len(order) < a.grad_accum:
            fresh = train[:]
            random.shuffle(fresh)
            order += fresh
        batch, order = order[:a.grad_accum], order[a.grad_accum:]
        n_tgt = sum(len(e["ids"]) - e["n_prompt"] for e in batch)
        tot, tot_ce, tot_kl = 0.0, 0.0, 0.0
        for ex in batch:
            ce, kl, _ = example_loss(model, ex, device, amp_dtype, teacher, a.kd_temp)
            loss = combine(ce, kl, a.kd_alpha, a.kd_temp, teacher is not None)
            scaler.scale(loss / n_tgt).backward()   # mean over all target tokens in the batch
            tot += loss.item()
            tot_ce += ce.item()
            tot_kl += kl.item()
        if not math.isfinite(tot):
            bad_steps += 1
            opt.zero_grad(set_to_none=True)
            print(f"step {step + 1}: non-finite loss ({tot}); skipped", flush=True)
            if bad_steps >= 3:
                sys.exit("loss was not finite 3 times: the model overflows in this dtype. "
                         "Use a GPU with bf16 (L4/A100) or --dtype bf16.")
            continue
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        rec = {"step": step, "train_loss": tot / n_tgt, "lr": sched.get_last_lr()[0],
               **({"train_ce": tot_ce / n_tgt, "train_kl": tot_kl / n_tgt} if teacher is not None else {}),
               "elapsed_s": round(time.time() - t0, 1),
               "max_mem_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2)}
        if step % a.eval_every == 0 or step == total_steps:
            rec.update(val_record())
            if val and objective(rec) < best:
                best = objective(rec)
                model.save_pretrained(out / "adapter_best")
        log.write(json.dumps(rec) + "\n")
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in rec.items()), flush=True)

    model.save_pretrained(out / "adapter")
    tok.save_pretrained(out / "adapter")
    print(f"saved {out / 'adapter'} (best validation {'objective' if teacher is not None else 'loss'} "
          f"{best:.4f}; adapter_best/ holds that checkpoint)")


if __name__ == "__main__":
    main()
