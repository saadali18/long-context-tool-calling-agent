"""Fixed settings of the quantization study (spec Task 5).

Everything that decides a result is here, so a run is described by this file plus the
environment variables read in `Settings.from_env`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

# Same llama.cpp commit as the Pi build (README, "llama.cpp build"), so GGUF layout and the
# quantization code match what the Pi runs.
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_COMMIT = "efbf6e80a5c121584736b5face7cfced9da707dd"
BFCL_REPO = "https://github.com/ShishirPatil/gorilla.git"
BFCL_COMMIT = "6ea57973c7a6097fd7c5915698c54c17c5b1b6c8"

HF_MODEL_1P7B = "Qwen/Qwen3-1.7B"
HF_MODEL_4B = "Qwen/Qwen3-4B"
PREFIX_1P7B = "qwen3-1.7b"
PREFIX_4B = "qwen3-4b"

# Qwen3-1.7B: 28 layers, 8 KV heads, head size 128 (spec, Task description)
ARCH = {
    PREFIX_1P7B: {"layers": 28, "kv_heads": 8, "head_dim": 128},
    PREFIX_4B: {"layers": 36, "kv_heads": 8, "head_dim": 128},
}

# Bytes per stored element of each KV-cache type (block size 32: q8_0 = 34 B, q4_0 = 18 B)
KV_BYTES_PER_ELEMENT = {"f16": 2, "q8_0": 34 / 32, "q4_0": 18 / 32, "q5_0": 22 / 32}

# K-V type pairs the CUDA build compiles FlashAttention kernels for. The Pi CPU build
# supports every pair, this list only limits the Kaggle build time.
FA_KV_PAIRS = ["f16-f16", "q8_0-q8_0", "q8_0-q4_0", "f16-q4_0", "q4_0-q4_0"]

# Weight formats measured with KL divergence. Q8_0 ignores an importance matrix.
SWEEP_FORMATS = ["Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q4_0", "IQ4_NL", "IQ4_XS", "Q3_K_M"]
IMATRIX_VARIANTS = ["none", "generic", "traces"]

# Tensor groups probed in the sensitivity study (one at a time raised to SENSITIVITY_TYPE)
SENSITIVITY_TENSOR_TYPES = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"]
SENSITIVITY_TYPE = "q8_0"

# Early-detail long tasks of the test split (docs/long_tasks.md): answer needs turn-1 info
EARLY_DETAIL_TASKS = ["a1_long_context_1", "a1_long_context_4", "a1_long_context_6"]

SPLIT_FILE = "splits/tasks_TradingBot_MessageAPI.json"
LONG_TASKS_FILE = "data/long_tasks.jsonl"


@dataclass
class EvalSet:
    """One text used for KL divergence: name, context length and number of chunks."""
    name: str
    ctx: int
    chunks: int


@dataclass
class HarnessConfig:
    """One configuration scored by the harness on the test split."""
    name: str
    model_key: str               # key into the model registry (see steps.model_path)
    ctx: int = 16384
    cache_type_k: str = "f16"
    cache_type_v: str = "f16"
    priority: int = 50
    est_minutes: float = 25


@dataclass
class Settings:
    out_dir: Path
    work_dir: Path
    seeds: list = field(default_factory = lambda: [0, 1, 2])
    deadline_hours: float = 11
    workers_per_gpu: int = 2
    cache_prompt: bool = True
    smoke: bool = False
    mock: bool = False
    run_4b: bool = False
    resume_dir: Path | None = None
    kv_base: str = "q4_k_m-traces"
    trace_eval_tasks: int = 5
    heartbeat_seconds: int = 60

    @classmethod
    def from_env(cls) -> "Settings":
        on_kaggle = Path("/kaggle/working").is_dir()
        default_out = "/kaggle/working/quant_out" if on_kaggle else str(REPO_ROOT / "outputs" / "quant_out")
        # /kaggle/working is capped at 20 GB and is saved; scratch (masters, sweep files) goes to /tmp
        default_work = "/tmp/quant_work" if on_kaggle else str(REPO_ROOT / "outputs" / "quant_work")
        resume = os.environ.get("RESUME_DIR", "").strip()
        seeds_text = os.environ.get("SEEDS", "0 1 2")
        return cls(
            out_dir = Path(os.environ.get("OUT_DIR", default_out)),
            work_dir = Path(os.environ.get("WORK_DIR", default_work)),
            seeds = [int(seed) for seed in seeds_text.split()],
            deadline_hours = float(os.environ.get("DEADLINE_HOURS", "11")),
            workers_per_gpu = int(os.environ.get("WORKERS_PER_GPU", "2")),
            cache_prompt = os.environ.get("CACHE_PROMPT", "1") == "1",
            smoke = os.environ.get("SMOKE", "0") == "1",
            mock = os.environ.get("MOCK", "0") == "1",
            run_4b = os.environ.get("RUN_4B", "0") == "1",
            resume_dir = Path(resume) if resume else None,
            kv_base = os.environ.get("KV_BASE", "q4_k_m-traces"),
            heartbeat_seconds = int(os.environ.get("HEARTBEAT_SECONDS", "60")),
        )


def eval_sets(smoke: bool) -> dict:
    """KL-divergence texts. trace_eval and wiki_eval rank weight formats, trace_long checks
    the KV cache at long context (where its error builds up)."""
    if smoke:
        return {
            "trace_eval": EvalSet("trace_eval", 1024, 2),
            "wiki_eval": EvalSet("wiki_eval", 512, 2),
            "trace_long": EvalSet("trace_long", 2048, 1),
        }
    return {
        "trace_eval": EvalSet("trace_eval", 2048, 8),
        "wiki_eval": EvalSet("wiki_eval", 512, 32),
        "trace_long": EvalSet("trace_long", 8192, 3),
    }


def harness_configs(settings: Settings) -> list:
    """Configurations scored with the harness, in the order they matter for the lineage."""
    kv_base = settings.kv_base
    configs = [
        HarnessConfig("f16", "f16", priority = 10, est_minutes = 35),
        HarnessConfig("q8_0", "q8_0-none", priority = 20, est_minutes = 25),
        HarnessConfig("q4_k_m", "q4_k_m-none", priority = 30, est_minutes = 22),
        HarnessConfig("q4_k_m-generic", "q4_k_m-generic", priority = 30, est_minutes = 22),
        HarnessConfig("q4_k_m-traces", "q4_k_m-traces", priority = 30, est_minutes = 22),
        HarnessConfig("mixed", "mixed", priority = 40, est_minutes = 22),
        HarnessConfig(f"{kv_base}__kv-q8_0-q8_0", kv_base, cache_type_k = "q8_0", cache_type_v = "q8_0",
                      priority = 40, est_minutes = 22),
        HarnessConfig(f"{kv_base}__kv-q8_0-q4_0", kv_base, cache_type_k = "q8_0", cache_type_v = "q4_0",
                      priority = 45, est_minutes = 22),
        HarnessConfig(f"{kv_base}__kv-q8_0-q8_0-c32k", kv_base, ctx = 32768, cache_type_k = "q8_0",
                      cache_type_v = "q8_0", priority = 45, est_minutes = 28),
        HarnessConfig("q4_0-traces", "q4_0-traces", priority = 50, est_minutes = 22),
        HarnessConfig(f"{kv_base}__kv-q4_0-q4_0", kv_base, cache_type_k = "q4_0", cache_type_v = "q4_0",
                      priority = 60, est_minutes = 22),
    ]
    if settings.run_4b:
        configs.append(HarnessConfig("4b-q4_k_m-traces", "4b-q4_k_m-traces", priority = 70, est_minutes = 40))
    if settings.smoke:
        keep = {"f16", "q4_k_m-traces", f"{kv_base}__kv-q8_0-q4_0"}
        configs = [config for config in configs if config.name in keep]
    return configs


def kv_bytes_per_token(prefix: str, cache_type_k: str, cache_type_v: str) -> float:
    """KV cache bytes per token: L x Hkv x dh x (bytes_K + bytes_V)."""
    arch = ARCH[prefix]
    elements = arch["layers"] * arch["kv_heads"] * arch["head_dim"]
    return elements * (KV_BYTES_PER_ELEMENT[cache_type_k] + KV_BYTES_PER_ELEMENT[cache_type_v])
