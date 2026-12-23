"""Task 6 pruning (lora/prune_layers.py) on a tiny random Qwen3. Needs torch + transformers; skipped otherwise.

  python -m pytest tests/test_prune_layers.py
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
tokenizers = pytest.importorskip("tokenizers")

ROOT = Path(__file__).resolve().parents[1]
CALIB = ROOT / "quant/artifacts/calib_traces.txt"


@pytest.fixture(scope="module")
def tiny(tmp_path_factory):
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3ForCausalLM
    d = tmp_path_factory.mktemp("tiny")
    text = CALIB.read_text()[:200000]
    t = Tokenizer(models.BPE(unk_token="[UNK]"))
    t.pre_tokenizer = pre_tokenizers.ByteLevel()
    t.train_from_iterator([text[i:i + 2000] for i in range(0, len(text), 2000)],
                          trainers.BpeTrainer(vocab_size=400, special_tokens=["[UNK]"]))
    tok = PreTrainedTokenizerFast(tokenizer_object=t, unk_token="[UNK]")
    cfg = Qwen3Config(vocab_size=tok.vocab_size, hidden_size=64, intermediate_size=128, num_hidden_layers=6,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=512)
    torch.manual_seed(0)
    Qwen3ForCausalLM(cfg).save_pretrained(d / "base")
    tok.save_pretrained(d / "base")
    return d


def run_prune(tiny, *extra):
    out = tiny / ("pruned" + "_".join(extra).replace("-", "").replace(",", ""))
    subprocess.run([sys.executable, "-m", "lora.prune_layers", "--model", str(tiny / "base"), "--out", str(out),
                    "--seq", "64", "--samples", "8", "--ppl-samples", "4", "--dtype", "float32",
                    "--calib", str(CALIB), *extra], cwd=ROOT, check=True, capture_output=True, text=True)
    return out


def test_prune_by_score_keeps_ends_and_renumbers(tiny):
    from transformers import AutoModelForCausalLM
    out = run_prune(tiny, "--n", "2", "--method", "bi")
    info = json.loads((out / "prune_info.json").read_text())
    assert info["method"] == "bi"
    assert info["layers_before"] == 6 and info["layers_after"] == 4
    assert 0 not in info["dropped"] and 5 not in info["dropped"]          # first and last protected
    scores = {int(k): v for k, v in info["scores"].items()}
    kept_middle = [i for i in range(1, 5) if i not in info["dropped"]]
    assert max(scores[i] for i in info["dropped"]) <= min(scores[i] for i in kept_middle)  # lowest dropped
    m = AutoModelForCausalLM.from_pretrained(out).eval()
    assert m.config.num_hidden_layers == 4 and len(m.model.layers) == 4
    assert [l.self_attn.layer_idx for l in m.model.layers] == [0, 1, 2, 3]
    x = torch.randint(0, 300, (1, 16))
    with torch.no_grad():
        a = m.generate(x, max_new_tokens=10, do_sample=False, use_cache=True)
        b = m.generate(x, max_new_tokens=10, do_sample=False, use_cache=False)
    assert torch.equal(a, b)  # the KV cache still lines up with the renumbered layers


def test_prune_given_layers(tiny):
    out = run_prune(tiny, "--drop", "2,3")
    info = json.loads((out / "prune_info.json").read_text())
    assert info["dropped"] == [2, 3] and info["layers_after"] == 4


# ------------------------------------------------------------------ v2: block method, answer tokens, KD

TEMPLATE = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
            "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def write_chat_data(tiny, n=12):
    """train/val jsonl shaped like lora.build_sft_data output; a minimal template stands in for Qwen3's."""
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(tiny / "base")
    tok.chat_template = TEMPLATE
    tok.save_pretrained(tiny / "base")
    text = CALIB.read_text()
    d = tiny / "chat"
    d.mkdir(exist_ok=True)
    for split, off in (("train", 0), ("val", 50000)):
        with (d / f"{split}.jsonl").open("w") as f:
            for i in range(n):
                s = off + i * 900
                ex = {"id": f"{split}{i}", "tools": [],
                      "messages": [{"role": "user", "content": text[s:s + 600]},
                                   {"role": "assistant", "content": "<think>" + text[s + 600:s + 800] + "</think>ok"}]}
                f.write(json.dumps(ex) + "\n")
    return d


def test_block_method_drops_a_consecutive_run(tiny):
    out = run_prune(tiny, "--n", "3", "--method", "block")
    info = json.loads((out / "prune_info.json").read_text())
    d = info["dropped"]
    assert info["method"] == "block" and d == list(range(d[0], d[0] + 3))
    assert d[0] >= 1 and d[-1] <= 4                                    # ends protected (6 layers)
    ang = {int(k): v for k, v in info["block_angle"].items()}
    allowed = [l for l in ang if 1 <= l and l + 3 <= 5]
    assert ang[d[0]] == min(ang[l] for l in allowed)


def test_auto_picks_lower_perplexity_on_answer_tokens(tiny):
    d = write_chat_data(tiny)
    out = run_prune(tiny, "--n", "2", "--method", "auto", "--score-data", str(d / "train.jsonl"),
                    "--val-data", str(d / "val.jsonl"), "--max-len", "4096")
    info = json.loads((out / "prune_info.json").read_text())
    assert info["scored_on"].startswith("answer tokens")
    c = info["candidates"]
    assert set(c) == {"bi", "block"}
    best = min(c, key=lambda k: c[k]["ppl"])
    assert info["method"] == best and info["dropped"] == c[best]["dropped"]
    assert abs(info["ppl_after"] - c[best]["ppl"]) < 1e-6


def test_candidate_check_restores_the_model(tiny):
    from transformers import AutoModelForCausalLM
    from lora.prune_layers import without_layers
    m = AutoModelForCausalLM.from_pretrained(tiny / "base").eval()
    x = torch.randint(0, 300, (1, 20))
    with torch.no_grad():
        before = m(x).logits
        with without_layers(m, [2, 3]):
            assert len(m.model.layers) == 4 and m.config.num_hidden_layers == 4
            mid = m(x).logits
        after = m(x).logits
    assert len(m.model.layers) == 6 and m.config.num_hidden_layers == 6
    assert [l.self_attn.layer_idx for l in m.model.layers] == list(range(6))
    assert torch.equal(before, after) and not torch.equal(before, mid)


def test_distillation_loss(tiny):
    """KL is zero against an identical teacher, positive against the unpruned teacher, and its
    gradient reaches the LoRA weights."""
    peft = pytest.importorskip("peft")
    from transformers import AutoModelForCausalLM
    from lora.train_lora import example_loss, combine
    d = write_chat_data(tiny, n=2)
    student_dir = run_prune(tiny, "--drop", "2,3")
    teacher = AutoModelForCausalLM.from_pretrained(tiny / "base").eval()
    ex = {"ids": list(range(5, 60)), "n_prompt": 30}
    dev = torch.device("cpu")

    same = peft.get_peft_model(AutoModelForCausalLM.from_pretrained(tiny / "base"),
                               peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    _, kl0, n = example_loss(same, ex, dev, torch.float32, teacher, 1.0)
    assert n == 25 and kl0.item() < 1e-5                             # LoRA starts as a no-op

    st = peft.get_peft_model(AutoModelForCausalLM.from_pretrained(student_dir),
                             peft.LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
    ce, kl, _ = example_loss(st, ex, dev, torch.float32, teacher, 2.0)
    assert kl.item() > 0
    loss = combine(ce, kl, 0.5, 2.0, True)
    assert abs(loss.item() - (0.5 * ce.item() + 0.5 * 4 * kl.item())) < 1e-3
    loss.backward()
    grads = [p.grad for nme, p in st.named_parameters() if "lora_B" in nme]
    assert grads and all(g is not None and g.abs().sum() > 0 for g in grads)
    ce2, kl2, _ = example_loss(st, ex, dev, torch.float32, None)
    assert kl2.item() == 0 and abs(ce2.item() - ce.item()) < 1e-4
