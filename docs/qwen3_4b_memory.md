# Qwen3-4B on the Pi: does it fit, and at what context?

This runbook covers the memory side of lineage step 3 (Task 5 size selection): Qwen3-4B in several GGUF formats, at 16k and 32k context, with a 16-bit or a Q8_0 KV cache.

Accuracy for 4B Q8_0 already exists ([results/cpu_4B_8b_think_18_tasks](../results/cpu_4B_8b_think_18_tasks/), host CPU, seed 0):

- 3 of 18 sessions passed; 67.2% per-turn accuracy (harness scorer).
- 8 requests went past 16k tokens. A larger model alone doesn't remove the overflow, so 32k is part of the sweep.

## Why these configurations

Qwen3-4B has 36 layers, 8 KV heads and a head size of 128. That is 144 KiB of KV cache per token (1.7B: 112 KiB), so 2.25 GiB at 16k and 4.5 GiB at 32k in 16-bit. A Q8_0 cache is 34/64 of that.

Expected totals: weights + KV cache + about 0.15 GiB compute buffer. Weight sizes are approximate GGUF sizes. The OS used about 0.6 GiB at idle (Nov 6 baseline). `*` = expected not to fit.

| Format | Weights GiB | 16k, f16 KV | 16k, q8_0 KV | 32k, f16 KV | 32k, q8_0 KV |
|---|---:|---:|---:|---:|---:|
| BF16 | 7.50 | 9.9 * | 8.8 * | 12.2 * | 10.0 * |
| Q8_0 | 3.99 | 6.4 (tight) | 5.3 | 8.6 * | 6.5 |
| Q4_K_M | 2.33 | 4.7 | 3.7 | 7.0 (marginal) | 4.9 |
| Q4_0 | 2.21 | 4.6 | 3.6 | 6.9 (marginal) | 4.8 |

The measurements below replace these estimates and the ones on slide 14.

## 1. Build the GGUF files (host, ~1 h)

Use llama.cpp at the Pi's commit (`efbf6e80a`); the script warns otherwise.

```bash
LLAMA_DIR=~/llama.cpp bash scripts/make_qwen3_4b_ggufs.sh      # Q8_0 Q4_K_M Q4_0 by default
# then run the scp line it prints
```

- The BF16 master stays on the host. Task 5's imatrix comparison (own traces vs generic text) starts from it.
- The script writes `qwen3-4b-sha256.txt`. Commit it with the results.

## 2. Startup memory sweep (Pi, ~1–2 min per configuration)

Before starting:

- Desktop off, nothing else running.
- `vcgencmd get_throttled` reads `0x0`.
- Fan forced on: `sudo pinctrl FAN_PWM op dl`. The FP16 runs reached the soft temperature limit (flags `0x80008`).
- Run `sudo -v` first, so the script can drop the page cache before each load. Each load is then a cold start from the SD card.

```bash
sudo -v
MODELS="$HOME/models/qwen3-4b-q8_0.gguf $HOME/models/qwen3-4b-q4_k_m.gguf $HOME/models/qwen3-4b-q4_0.gguf" \
OUT=$PWD/results/pi_4b_memory_sweep nohup bash scripts/memory_sweep.sh > results/pi_4b_memory_sweep.log 2>&1 &
tail -f results/pi_4b_memory_sweep.log
python3 scripts/summarize_memory.py results/pi_4b_memory_sweep --write
```

What the sweep does for each configuration:

- Starts `llama-server` with `-np 1 -fa on -ctk/-ctv <kv>`, as the harness would.
- Waits for it to listen.
- Records:
  - peak RSS (VmHWM)
  - anonymous vs file-backed RSS
  - `free -m` before and after loading
  - llama.cpp's own buffer sizes (model / KV / compute)
  - load time, temperature, throttling
- Stops the server.

A configuration that fails to load is recorded as `failed`, not skipped. Optional extras:

- **BF16:** add `~/models/qwen3-4b-bf16.gguf` to `MODELS` to document that it doesn't fit.
- **`--mlock` check:** for the borderline rows, rerun with `MLOCK=1` (needs `ulimit -l unlimited`). If the weights can't be locked in RAM, the configuration doesn't fit.

```bash
MLOCK=1 CTXS=16384 KVS=f16 MODELS=$HOME/models/qwen3-4b-q8_0.gguf OUT=$PWD/results/pi_4b_memory_sweep bash scripts/memory_sweep.sh
```

Re-running into the same `OUT` appends rows to the same CSV.

## 3. Fill tests: the real "does it fit" check (Pi, ~30–60 min each)

Startup memory isn't the whole story. llama.cpp memory-maps the weights, so when RAM runs short the kernel drops weight pages and re-reads them from the SD card. Nothing crashes: decode just collapses.

So fill the KV cache to near full and watch paging. [scripts/lineage_bench.sh](../scripts/lineage_bench.sh) runs the same measurements as `baseline_bench.sh` (which stays untouched for the BF16 baseline), adds the KV-type and flash-attention settings, and logs vmstat and llama-bench's peak RSS. A fill test also gives the throughput-vs-context numbers every lineage step needs.

Run it for every fits or marginal row:

```bash
# 16k configurations
MODEL=~/models/qwen3-4b-q8_0.gguf KV_TYPE=f16 FA=1 SKIP_MEM=1 SKIP_BW=1 DEPTHS=0,2048,8192,15360 \
  OUT=$PWD/results/pi_4b_q8_0_fill_c16k_kvf16 nohup bash scripts/lineage_bench.sh > results/fill.log 2>&1 &
# 32k configurations: add a ~31k depth
MODEL=~/models/qwen3-4b-q4_0.gguf KV_TYPE=q8_0 FA=1 SKIP_MEM=1 SKIP_BW=1 DEPTHS=0,2048,8192,15360,31000 \
  OUT=$PWD/results/pi_4b_q4_0_fill_c32k_kvq8_0 nohup bash scripts/lineage_bench.sh > results/fill.log 2>&1 &

python3 scripts/summarize_memory.py results/pi_4b_memory_sweep \
  --fill results/pi_4b_*_fill_* --write
```

A configuration **fits** when all of these hold:

1. Peak RSS plus the OS's idle use leaves at least 512 MiB of the board.
2. During the fill test, swap in/out stays 0 and disk reads (`bi`) stay near 0.
3. Decode speed doesn't fall off a cliff at the deepest depth.

Flag any run where the throttled column says yes.

The fill table also gives the bandwidth check (slide 9 method):

- (GGUF bytes + KV bytes per token × depth) × decode tokens/s, compared with the measured 12.6 GB/s.
- Slide 13 claims Q4_0 reaches the bandwidth roof; this tests that claim for 4B.

## 4. What goes in the lineage

The summary gives one row per configuration:

- format, context, KV type
- file size; KV and compute buffers; peak RSS
- memory left on the board; verdict
- prefill and decode tokens/s at each depth
- decode bandwidth used
- paging, max temperature, throttling, mean power

Still needed to finish the size-vs-precision comparison (host, same harness, 3 seeds):

- Accuracy for 4B Q4_K_M and Q4_0.
- With `--cache-prompt`, if prompt caching is kept.
- With `-c 32768`, if a 32k configuration fits. This directly targets the 18% of turns lost to overflow.

### Notes on the numbers

- **Repacked formats.** Q4_0 on Arm is repacked into a `CPU_REPACK` buffer at load time. Building that copy reads the original file pages, so RSS counts those weights twice even though the kernel can drop the file copy. The summary prints a lower bound for these, and the fill test decides.
- **Why the KV-cache flags matter.** `-fa on` is required for a quantized V cache. `-np 1` matches the harness. The Nov 6 baseline used the default of 4 slots sharing one 16k cache, which gives the same total KV size.
- **Same build throughout.** Every run uses `build-baseline` (`efbf6e80a`). If the tuned Task 4 build gets kept, rerun the startup sweep with `BIN=` pointing at it.
