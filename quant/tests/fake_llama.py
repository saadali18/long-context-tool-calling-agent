"""Stand-in for llama.cpp tools in MOCK=1 runs (tests the orchestration without a GPU).

  fake_llama.py <tool> <llama.cpp arguments>

Writes the files the real tool would write and prints the summary lines the parsers read.
Numbers are made up but deterministic: fewer bits give a larger KL divergence.
"""

import hashlib
import sys
from pathlib import Path

BITS = {"q8_0": 8.5, "q6_k": 6.6, "q5_k_m": 5.7, "q4_k_m": 4.9, "q4_0": 4.5, "iq4_nl": 4.5, "iq4_xs": 4.3,
        "q3_k_m": 3.9, "f16": 16}


def option(args: list, name: str, default = None):
    return args[args.index(name) + 1] if name in args else default


def jitter(text: str) -> float:
    return int(hashlib.sha1(text.encode()).hexdigest()[:6], 16) / 0xFFFFFF


def main() -> None:
    tool, args = sys.argv[1], sys.argv[2:]
    if "--version" in args:
        print("version: 0 (mock)")
        return
    if tool == "llama-quantize":
        positional = [arg for index, arg in enumerate(args) if not arg.startswith("--")
                      and (index == 0 or not args[index - 1].startswith("--"))]
        target, format_name = positional[1], positional[2].lower()
        bits = BITS.get(format_name, 5)
        upgrades = args.count("--tensor-type") + (1 if "--token-embedding-type" in args else 0)
        bits = bits + 0.15 * upgrades
        size = 2030 * bits / 8 + 20 * jitter(target)
        Path(target).write_bytes(b"GGUF" + b"0" * 1024)
        print(f"llama_model_quantize_impl: quant size  = {size:8.2f} MiB ({bits:.2f} BPW)")
    elif tool == "llama-imatrix":
        Path(option(args, "-o")).write_bytes(b"IMAT")
        print(f"compute_imatrix: computing over {option(args, '--chunks', '10')} chunks, n_ctx=512")
    elif tool == "llama-perplexity":
        base = option(args, "--kl-divergence-base")
        model = option(args, "-m")
        if "--kl-divergence" not in args:
            Path(base).write_bytes(b"KLD")
            print("Final estimate: PPL = 7.1234 +/- 0.05")
            return
        name = Path(model).name.lower()
        bits = next((value for key, value in BITS.items() if key in name), 5)
        if "-mixed" in name:
            bits = 5.6
        if "sens-" in name:
            bits = bits + 0.6 * jitter(name)
        if "traces" in name:
            bits = bits + 0.2
        cache = (option(args, "-ctk", "f16"), option(args, "-ctv", "f16"))
        penalty = {"f16": 0, "q8_0": 0.002, "q4_0": 0.02}
        kld = 0.6 * 2 ** (-(bits - 3)) + penalty.get(cache[0], 0) * 2 + penalty.get(cache[1], 0) + 0.001 * jitter(name)
        print(f"Mean PPL(Q)                   :   7.5000 ±   0.0500")
        print(f"Mean ln(PPL(Q)/PPL(base))     :   {kld / 2:.6f} ±   0.0010")
        print(f"Mean    KLD:   {kld:.6f} ±   0.000100")
        print(f"Maximum KLD:   {kld * 40:.6f}")
        print(f"99.9%   KLD:   {kld * 20:.6f}")
        print(f"99.0%   KLD:   {kld * 8:.6f}")
        print(f"Median  KLD:   {kld / 3:.6f}")
        print(f"RMS Δp    :  {kld * 30:.3f} ± 0.010 %")
        print(f"Same top p: {100 - kld * 60:.3f} ± 0.100 %")
    else:
        print(f"{tool}: nothing to do in mock mode")


if __name__ == "__main__":
    main()
