# Quantization (spec Task 5): weights and KV cache for Qwen3-1.7B

This folder runs the whole Task 5 study as one unattended Kaggle job and hands the Pi a short list of
GGUF files to measure. Accuracy runs on the host with identical GGUF files and the same llama.cpp
commit (`efbf6e80a`), which the spec allows; speed, memory and power are measured on the Pi with
`pi_quant_bench.sh`.

Lineage position: on top of the last accepted step, **F16 + prompt caching** (`--cache-prompt`).
Every configuration is scored on the same 18 held-out test tasks (13 BFCL + 5 long tasks), thinking on,
Qwen3 sampling, 3 seeds, exactly like the `gpu_*_think_18_tasks_seed*` runs.

## What it measures

| Part | What | Spec item |
|---|---|---|
| 1. Weight formats | Q8_0, Q6_K, Q5_K_M, Q4_K_M, Q4_0, IQ4_NL, IQ4_XS, Q3_K_M: size and KL divergence from F16 on held-out traces and on WikiText-2 | "at least two GGUF formats" |
| 2. Importance matrix | Each format with no imatrix, a **generic** imatrix (WikiText-2) and a **traces** imatrix (our own trace-split sessions), same number of 512-token chunks | "imatrix on your own traces vs generic text" |
| 3. Mixed precision | Sensitivity of 36 tensor groups (7 tensor types, token embedding, 28 layers), each raised alone from Q4_K_M to Q8_0; greedy recipe by KL drop per MiB, at the size of uniform Q5_K_M | "beyond basic llama.cpp: mixed precision" |
| 4. KV cache | f16, q8_0/q8_0, q8_0/q4_0 (K kept at 8 bits, V at 4: keys carry the outlier channels, as in KIVI), f16/q4_0, q4_0/q4_0; KL divergence over 8k-token windows, alone and on top of quantized weights | "KV-cache quantization, checked on the early-detail tasks" |
| 5. Task metrics | Harness on the test split for F16, Q8_0, Q4_K_M (none / generic / traces), mixed, Q4_0, and the KV types, including a **32k context with a q8_0 cache** (the requests that overflow 16k are the largest single failure cause in the F16 runs) | session success and call validity |

KL divergence is the precise quality signal (deterministic, thousands of tokens); the harness numbers
carry the seed spread (about ±0.1 per-turn accuracy over 3 seeds in the FP16 runs), so small format
differences show up in KL divergence first. Early-detail tasks (a1_long_context_1, 4, 6) are reported
separately for every KV configuration.

No test task reaches calibration or tuning: the traces imatrix uses 16 trace-split tasks, the
KL-divergence text uses the 5 other trace-split tasks, and the mixed recipe is chosen on that text.

## Run on Kaggle (Save & Run All)

1. Push this branch (`feature/quantization`) to GitHub. The notebook clones it.
2. Kaggle > New Notebook > File > Import Notebook > `quant/kaggle/quant_kaggle.ipynb`.
3. Settings: **Accelerator GPU T4 x2**, **Internet on**.
4. Optional but recommended: run all cells interactively with `SMOKE = "1"` (about 45 min, mostly the
   llama.cpp build). Check the last lines say `FINISHED {'done': ...}` with no failures.
5. Set `SMOKE = "0"`, then **Save Version > Save & Run All (Commit)**. Expected 7 to 10 h; the job stops
   starting new work at `DEADLINE_HOURS` (11) and always saves its output.
6. Progress: open the running version's log. A `HEARTBEAT` line every 60 s shows elapsed time, jobs
   done/failed/skipped, free scratch disk, GPU use, and what each of the 4 lanes is doing (for a
   harness run, the task it is on, e.g. `task 7/18`).
7. If anything was skipped or failed: Add Input > Your Work > the finished version, commit again.
   `RESUME_DIR` is set automatically and finished jobs are not repeated; the llama.cpp build is reused
   from the cached binaries.

Output (`/kaggle/working`):

| Path | Content |
|---|---|
| `SUMMARY.md` | all tables (also in `quant_out/results/quant/`) |
| `quant_results.zip` | everything except GGUF files: commit this into the repo |
| `quant_out/models/` | GGUFs for the Pi + `sha256.txt` |
| `quant_out/artifacts/` | imatrix files, calibration and evaluation text, `recipe_mixed.json`, `recipe_mixed_tensor_types.txt`, build info |
| `quant_out/results/quant/harness/<config>_seed<N>/` | normal harness folders (`bfcl_scores.json`, `sessions.jsonl`, ...) |
| `quant_out/results/quant/kld/`, `sensitivity/` | one JSON per measurement |
| `quant_out/results/quant/logs/` | build, quantize, imatrix, perplexity, harness and server logs |

Settings (environment variables, set in the notebook's second cell):

| Variable | Default | Meaning |
|---|---|---|
| `SMOKE` | 0 | 1 = 2 formats, 2 sensitivity groups, 1 seed, 2 tasks of 1 turn |
| `DEADLINE_HOURS` | 11 | no job starts unless its estimate fits; commands are cut 40 min after |
| `WORKERS_PER_GPU` | 2 | lanes per GPU (a 1.7B server uses about 6 GiB of the T4's 16) |
| `SEEDS` | `0 1 2` | harness seeds |
| `CACHE_PROMPT` | 1 | harness `--cache-prompt` |
| `KV_BASE` | `q4_k_m-traces` | weights under the KV-cache runs |
| `RUN_4B` | 0 | add Qwen3-4B Q4_K_M (traces imatrix) for size selection; lowest priority |
| `RESUME_DIR` | auto | output folder of an earlier run |

## Hand-off to the Pi (teammate running the device)

1. Download `quant_out/models/*.gguf` and `sha256.txt`; copy to `~/models/` on the Pi and check the sums.
   The files are made by llama.cpp `efbf6e80a`, the Pi's commit.
2. Measure speed, memory and power for each file (and the KV types on the chosen one):

```bash
cd ~/long-context-tool-calling-agent && git pull
MODELS="$HOME/models/qwen3-1.7b-q8_0-none.gguf $HOME/models/qwen3-1.7b-q4_k_m-traces.gguf \
        $HOME/models/qwen3-1.7b-q4_0-traces.gguf $HOME/models/qwen3-1.7b-mixed.gguf" \
  nohup bash quant/pi_quant_bench.sh > results/pi_quant_bench.log 2>&1 &
KVS="f16-f16 q8_0-q8_0 q8_0-q4_0 q4_0-q4_0" MODELS=$HOME/models/qwen3-1.7b-q4_k_m-traces.gguf \
  OUT=$PWD/results/pi_quant_kv nohup bash quant/pi_quant_bench.sh > results/pi_quant_kv.log 2>&1 &
```

3. Per-turn latency and energy on real sessions: the usual harness command with the new file, e.g.
   one test task with prompt caching:

```bash
~/llama.cpp/build-baseline/bin/llama-server -m ~/models/qwen3-1.7b-q4_k_m-traces.gguf -c 16384 -t 4 \
  --jinja -np 1 -fa on --host 127.0.0.1 --port 8080
python3 -m harness.run --bfcl-root $B --split splits/tasks_TradingBot_MessageAPI.json --which test \
  --extra-tasks data/long_tasks.jsonl --ids multi_turn_long_context_100 --cache-prompt \
  --out results/pi_q4_k_m_traces_cache_100
```

Notes for reading the Pi numbers: on the A76 (dotprod, no i8mm) llama.cpp repacks Q4_0, Q4_K, Q5_K, Q6_K,
Q8_0 and IQ4_NL into interleaved layouts at load time (`CPU_REPACK` buffers), but not IQ4_XS, so IQ4_XS
can be slower than its size suggests. Decode reads all weights per token, so a Q4 file should decode
about 3 times faster than F16 if decode becomes bandwidth-bound; the bandwidth check is
(GGUF bytes + KV bytes per token x depth) x tokens/s against the measured 12.6 GB/s.

To rebuild a file on the Pi instead of downloading it (same commit; bytes can differ slightly from x86):

```bash
~/llama.cpp/build-baseline/bin/llama-quantize --imatrix imatrix_traces.gguf \
  ~/models/qwen3-1.7b-bf16.gguf ~/models/qwen3-1.7b-q4_k_m-traces.gguf Q4_K_M
# mixed recipe (add --token-embedding-type q8_0 if recipe_mixed.json lists it)
~/llama.cpp/build-baseline/bin/llama-quantize --imatrix imatrix_traces.gguf \
  --tensor-type-file recipe_mixed_tensor_types.txt ~/models/qwen3-1.7b-bf16.gguf ~/models/qwen3-1.7b-mixed.gguf Q4_K_M
```

## Hand-off to LoRA (Task 6)

LoRA trains on the original BF16 weights and is merged before quantization, so quantization runs
again on the merged model. Recompute the traces imatrix on the merged model (its activations
changed), then reuse the chosen format and recipe; compare base and LoRA in the same format, as
`lora/README.md` on `feature/lora-fp16` says.

## Files

| File | Role |
|---|---|
| `orchestrate.py` | job graph, lanes, deadline guard, heartbeat, resume |
| `pipeline.py` | build, models, traces, imatrix, KL divergence, sensitivity, recipe, harness steps |
| `config.py` | formats, KV pairs, harness configurations, eval texts, settings |
| `record_traces.py` | `harness.run` plus full transcripts (trace split only) |
| `build_corpus.py` | transcripts to calibration and evaluation text, rendered with llama-server's own template |
| `recipe.py`, `parse_logs.py`, `summarize_quant.py` | recipe selection, log parsers, tables |
| `pi_quant_bench.sh` | Pi speed, memory, power per GGUF and KV type |
| `kaggle/quant_kaggle.ipynb` | the notebook |
| `tests/` | `test_quant.py` (unit tests), `fake_llama.py` and `mock_server_extra.py` for `MOCK=1` |

Offline check, no GPU and no packages: `python3 -m unittest quant.tests.test_quant` and
`MOCK=1 python3 -m quant.orchestrate` (whole job graph against fake tools and the mock server,
under a minute).

## Known limits

- Host accuracy uses CUDA kernels; the Pi uses Arm CPU kernels on the same weights. Small numeric
  differences are expected; spot-check one configuration on the Pi (task 100) as the spec allows.
- `llama-perplexity` tokenizes chat markers such as `<|im_start|>` as plain text; the KL comparison is
  still like-for-like (same tokens for F16 and every quantized file). The imatrix uses `--parse-special`.
- The 4B imatrix (RUN_4B=1) is computed on traces produced by the 1.7B model, from 4B's Q8_0 file
  (4B F16 does not leave room on a T4 next to another lane).
