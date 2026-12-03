#!/usr/bin/env python3
"""Summarize the Pi memory experiments into the tables we report.

    python3 scripts/summarize_memory.py results/memory_sweep_<date>                 # startup sweep
    python3 scripts/summarize_memory.py results/memory_sweep_<date> \
        --fill results/pi_4b_q8_0_fill_kvf16 results/pi_4b_q4_0_fill_kvf16 --write  # + fill tests

Table 1 (startup sweep, from scripts/memory_sweep.sh): what each (model, context, KV type)
costs once loaded, how much of the 8 GB board is left, and a verdict.
Table 2 (fill tests, from scripts/baseline_bench.sh): throughput at each depth, llama-bench peak
RSS, paging (vmstat swap in/out, disk reads) and thermals while the KV cache is really filled,
plus the decode bandwidth check (bytes read per token x tokens/s vs the measured 12.6 GB/s).

How "need" is counted. llama.cpp memory-maps the GGUF, so weight pages are file-backed (RssFile)
and the KV cache / compute buffers / repacked weights are anonymous (RssAnon). Peak RSS (VmHWM)
plus what the OS already used at idle is the memory the configuration needs. One caveat: formats
that llama.cpp repacks at load time (Q4_0 on Arm -> CPU_REPACK buffer) read the original pages to
build the anonymous copy, so those file pages are counted twice although the kernel can drop them.
For those we also print a lower bound (RssAnon + non-repacked mapped weights) and let the fill
test decide.
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

MiB = 1024 * 1024
# Qwen3 family: (layers, kv heads, head dim). KV bytes/token = 2 * L * Hkv * dh * bytes/elem.
ARCH = {
    "0.6b": (28, 8, 128),
    "1.7b": (28, 8, 128),
    "4b": (36, 8, 128),
    "8b": (36, 8, 128),
    "14b": (40, 8, 128),
}
KV_BYTES = {"f32": 4, "f16": 2, "bf16": 2, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32,
            "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}


def arch_for(name: str, override: tuple | None):
    if override:
        return override
    m = re.search(r"qwen3[-_]?(0\.6b|1\.7b|4b|8b|14b)", name.lower())
    return ARCH.get(m.group(1)) if m else None


def kv_per_token(arch, kv: str) -> float | None:
    if not arch or kv not in KV_BYTES:
        return None
    L, h, d = arch
    return 2 * L * h * d * KV_BYTES[kv]


def num(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def fmt(x, nd=0):
    return "–" if x is None else f"{x:,.{nd}f}"


def buffers(cfg_dir: Path) -> dict:
    """Sum llama.cpp's own buffer report per kind; split mapped vs repacked weights."""
    out = {"mapped": 0.0, "repack": 0.0, "model": 0.0}
    f = cfg_dir / "buffers.txt"
    if not f.exists():
        return out
    for line in f.read_text().splitlines():
        m = re.search(r"(\S+)\s+model buffer size\s*=\s*([\d.]+) MiB", line)
        if m:
            v = float(m.group(2))
            out["model"] += v
            if "REPACK" in m.group(1).upper():
                out["repack"] += v
            elif "MAPPED" in m.group(1).upper():
                out["mapped"] += v
    return out


# ---------------------------------------------------------------- startup sweep
def sweep_table(sweep_dir: Path, margin_mib: float, arch_override) -> list[str]:
    rows = list(csv.DictReader(open(sweep_dir / "memory_sweep.csv")))
    lines = [
        f"### Startup memory: {sweep_dir.name}",
        "",
        "| Model | Ctx | KV | Status | File MiB | KV MiB (est / llama.cpp) | Compute MiB | Peak RSS MiB | "
        "Anon / File MiB | OS idle MiB | Need MiB | Left of board MiB | Verdict |",
        "|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    notes = set()
    for r in rows:
        arch = arch_for(r["model"], arch_override)
        ctx = int(r["ctx"])
        kvpt = kv_per_token(arch, r["kv"])
        kv_est = kvpt * ctx / MiB if kvpt else None
        file_mib = num(r["file_bytes"]) / MiB if num(r["file_bytes"]) else None
        total = num(r["mem_total_kb"]) / 1024 if num(r["mem_total_kb"]) else None
        os_idle = (num(r["mem_total_kb"]) - num(r["idle_avail_kb"])) / 1024 if num(r["idle_avail_kb"]) else None
        hwm = num(r["vmhwm_kb"]) / 1024 if num(r["vmhwm_kb"]) else None
        anon = num(r["rss_anon_kb"]) / 1024 if num(r["rss_anon_kb"]) else None
        rfile = num(r["rss_file_kb"]) / 1024 if num(r["rss_file_kb"]) else None
        cfg = f"{r['model']}_c{r['ctx']}_kv{r['kv']}" + ("_mlock" if r.get("mlock") == "1" else "")
        buf = buffers(sweep_dir / cfg)

        mlock = " (mlock)" if r.get("mlock") == "1" else ""
        if r["status"] != "ok":
            verdict = f"**no** ({r['status']})"
            need = left = None
        else:
            need = hwm + os_idle if hwm is not None and os_idle is not None else None
            left = total - need if need is not None and total else None
            if left is None:
                verdict = "?"
            elif left >= margin_mib:
                verdict = "fits"
            elif left >= 0:
                verdict = "marginal"
            else:
                verdict = "no"
            if buf["repack"] and anon is not None and os_idle is not None and left is not None and left < margin_mib:
                # drop the file pages that were only read to build the repacked (anonymous) copy
                low = anon + max((rfile or 0) - buf["repack"], 0) + os_idle
                notes.add("repack")
                verdict += f" (repacked; lower bound leaves {fmt(total - low)} MiB, see fill test)"
        if buf["repack"]:
            notes.add("repack")
        lines.append(
            f"| {r['model']}{mlock} | {ctx // 1024}k | {r['kv']} | {r['status']} | {fmt(file_mib)} | "
            f"{fmt(kv_est)} / {r['kv_buf_mib'] or '–'} | {r['compute_buf_mib'] or '–'} | {fmt(hwm)} | "
            f"{fmt(anon)} / {fmt(rfile)} | {fmt(os_idle)} | {fmt(need)} | {fmt(left)} | {verdict} |"
        )
    lines += [
        "",
        f"Need = peak server RSS (VmHWM) + memory the OS used at idle. Fits = at least {margin_mib:.0f} MiB of the "
        "board left for the harness and monitoring; marginal = 0 to that margin. Confirm every fits/marginal row "
        "with a fill test (no swap-in/out, disk reads near 0 while decoding).",
    ]
    if "repack" in notes:
        lines.append("Repacked formats (CPU_REPACK buffer, e.g. Q4_0 on Arm) count some weights twice in RSS; "
                     "the lower bound drops the file pages that were only read to build the repacked copy.")
    return lines


# ---------------------------------------------------------------- fill tests
def parse_speed(path: Path) -> list[tuple[str, int, float]]:
    """llama-bench markdown -> [(pp|tg, depth, t/s)]; columns are located by header name."""
    res, header = [], None
    if not path.exists():
        return res
    for line in path.read_text().splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if "test" in cells and "t/s" in cells:
            header = cells
            continue
        if not header or set(cells[0]) <= set("-: "):
            continue
        test, ts = cells[header.index("test")], cells[header.index("t/s")]
        m = re.match(r"(pp|tg)\d+(?: @ d(\d+))?", test)
        if m:
            res.append((m.group(1), int(m.group(2) or 0), float(ts.split()[0])))
    return res


def parse_vmstat(path: Path) -> dict:
    out = {"max_si": None, "max_so": None, "mean_bi": None, "max_bi": None, "swap_growth_mib": None}
    if not path.exists():
        return out
    idx, rows = None, []
    for line in path.read_text().splitlines():
        parts = line.split()
        if "si" in parts and "bi" in parts:
            idx = {k: parts.index(k) for k in ("swpd", "si", "so", "bi")}
            continue
        if idx and parts and parts[0].isdigit():
            try:
                rows.append({k: int(parts[i]) for k, i in idx.items()})
            except (ValueError, IndexError):
                pass
    rows = rows[1:]  # the first vmstat line is an average since boot
    if rows:
        out["max_si"] = max(r["si"] for r in rows)
        out["max_so"] = max(r["so"] for r in rows)
        out["max_bi"] = max(r["bi"] for r in rows)
        out["mean_bi"] = sum(r["bi"] for r in rows) / len(rows)
        out["swap_growth_mib"] = (max(r["swpd"] for r in rows) - rows[0]["swpd"]) / 1024
    return out


def parse_thermal(path: Path) -> dict:
    out = {"max_temp": None, "throttled": None, "mean_w": None}
    if not path.exists():
        return out
    rows = list(csv.DictReader(open(path)))
    temps = [num(r.get("temp_c")) for r in rows if num(r.get("temp_c")) is not None]
    watts = [num(r.get("pmic_power_w")) for r in rows if num(r.get("pmic_power_w")) is not None]
    flags = {r.get("throttled") for r in rows if r.get("throttled")}
    out["max_temp"] = max(temps) if temps else None
    out["mean_w"] = sum(watts) / len(watts) if watts else None
    # bits 0-3 = happening now (under-voltage, freq capped, throttled, soft temp limit)
    out["throttled"] = any(int(f, 16) & 0xF for f in flags if f.startswith("0x")) if flags else None
    return out


def fill_table(dirs: list[Path], bw_gbs: float, arch_override) -> list[str]:
    lines = [
        "### Fill tests (llama-bench, KV cache filled to each depth)",
        "",
        "| Run | KV | Depth | Prefill t/s | Decode t/s | Decode GB/s (of " + f"{bw_gbs:g})" +
        " | Bench peak RSS MiB | Max swap in/out | Mean / max disk read (kB/s) | Max °C | Throttled | Mean W |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|",
    ]
    for d in dirs:
        meta = (d / "metadata.txt").read_text() if (d / "metadata.txt").exists() else ""
        model = re.search(r"^model:\s+(\S+)", meta, re.M)
        model = model.group(1) if model else d.name
        mbytes = re.search(r"^model bytes:\s+(\d+)", meta, re.M)
        mbytes = int(mbytes.group(1)) if mbytes else None
        kv = re.search(r"kv_type=(\S+)", meta)
        kv = kv.group(1) if kv and kv.group(1) != "default" else "f16"
        rss = None
        if (d / "bench_time.txt").exists():
            m = re.search(r"Maximum resident set size \(kbytes\): (\d+)", (d / "bench_time.txt").read_text())
            rss = int(m.group(1)) / 1024 if m else None
        vm, th = parse_vmstat(d / "vmstat.log"), parse_thermal(d / "thermal_power.csv")
        speeds = parse_speed(d / "speed.md")
        depths = sorted({dep for _, dep, _ in speeds}) or [None]
        kvpt = kv_per_token(arch_for(Path(model).name, arch_override), kv)
        for i, dep in enumerate(depths):
            pp = next((v for k, dd, v in speeds if k == "pp" and dd == dep), None)
            tg = next((v for k, dd, v in speeds if k == "tg" and dd == dep), None)
            gbs = None
            if tg and mbytes and kvpt is not None:
                gbs = (mbytes + kvpt * dep) * tg / 1e9
            first = i == 0
            lines.append(
                f"| {d.name if first else ''} | {kv if first else ''} | {fmt(dep)} | {fmt(pp, 2)} | {fmt(tg, 2)} | "
                + (f"{gbs:.1f} ({100 * gbs / bw_gbs:.0f}%)" if gbs else "–") + " | "
                + (f"{fmt(rss)} | {vm['max_si']}/{vm['max_so']} | {fmt(vm['mean_bi'])} / {fmt(vm['max_bi'])} | "
                   f"{fmt(th['max_temp'], 1)} | {'yes' if th['throttled'] else 'no' if th['throttled'] is not None else '–'} | "
                   f"{fmt(th['mean_w'], 2)} |" if first else "| | | | | |")
            )
    lines += [
        "",
        "A configuration really fits if swap in/out stays 0 and disk reads stay near 0 while decoding: with "
        "mmap'd weights, running out of RAM shows up as weights re-read from the SD card, not as a crash. "
        "Decode GB/s = (GGUF bytes + KV bytes/token x depth) x decode t/s.",
    ]
    return lines


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep_dirs", nargs="*", type=Path, help="output folders of scripts/memory_sweep.sh")
    ap.add_argument("--fill", nargs="*", type=Path, default=[], help="output folders of baseline_bench.sh fill tests")
    ap.add_argument("--margin-mib", type=float, default=512, help="headroom required for 'fits' (default 512)")
    ap.add_argument("--bw-gbs", type=float, default=12.6, help="measured memory bandwidth (sysbench, GB/s)")
    ap.add_argument("--arch", help="override L,Hkv,dh for the KV estimate, e.g. 36,8,128")
    ap.add_argument("--write", action="store_true", help="also write summary.md into the first folder")
    a = ap.parse_args()
    if not a.sweep_dirs and not a.fill:
        ap.error("give at least one sweep folder or --fill folder")
    arch = tuple(int(x) for x in a.arch.split(",")) if a.arch else None

    out: list[str] = []
    for d in a.sweep_dirs:
        out += sweep_table(d, a.margin_mib, arch) + [""]
    if a.fill:
        out += fill_table(a.fill, a.bw_gbs, arch)
    text = "\n".join(out).rstrip() + "\n"
    sys.stdout.write(text)
    if a.write:
        dest = (a.sweep_dirs or a.fill)[0] / "summary.md"
        dest.write_text(text)
        print(f"\nwrote {dest}", file=sys.stderr)


if __name__ == "__main__":
    main()
