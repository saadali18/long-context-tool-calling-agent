# Task 7: tool-output filter (context management)

## The problem

In long-context mode BFCL pads five TradingBot tools with filler. Even after our cap
(lists at 500, transaction history at 100), one `get_stock_info` call is about 7,900
tokens, because of the MA(5) and MA(20) lists. Two or three such calls fill the 16k
context. The model also wastes time reading and sometimes copying the filler.

## What the filter does

Before a tool result goes into the chat, `harness/context_filter.py` shortens it:

- a list longer than 20 items keeps its first 20, then `"... N more items not shown"`;
- a string longer than 300 characters is cut, then `"... [N more chars]"`.

Short outputs are passed through byte for byte. Example (`get_watchlist`, task 100):

```
raw   (3,488 chars): ['NVDA', 'JHGUN', 'LMAT', ... 500 tickers]
shown   (168 chars): ['NVDA', 'JHGUN', ..., 'J', '... 481 more items not shown']
```

Turn it on with `--filter-outputs` (limits: `--filter-max-items`, `--filter-max-chars`).
The setting is saved in `metadata.json` under `config.output_filter`, and every call in
`requests.jsonl` now has `result_chars` (raw) and `shown_chars` (what the model saw).

## Why scoring stays fair

Only the chat message changes. `harness/runner.py` still keeps the raw result in
`model_results_all` and still compares the real backend state, so BFCL's checks are the
same as before. A mock run that replays the correct calls with the filter on scores
13/13 sessions and 62/62 calls (`tests/mock_server.py`, `--mode gt`).

## Why it does not hide anything the task needs

`scripts/check_filter_safety.py` replays the correct calls of all 39 tasks (13 test,
20 trace, 6 of our long tasks). Result, saved in `results/filter_safety.json`:

| Check | Result |
|---|---|
| Longest real list without filler | 4 items (limit 20) |
| Longest real string without filler | 86 chars (limit 300) |
| Correct-answer values that the filter hides | 0 |

BFCL adds the filler after the real entries, so cutting the tail only removes filler.

## Expected saving (offline, before any model run)

Tool output over the correct calls of all 39 tasks:

- characters: 640,212 → 108,822 (83% less)
- tokens: about 412k → 40k (about 90% less; estimated from the measured tokens per
  character of each tool, `results/tool_tokens_qwen3_cap500.json`. Pass
  `--tokenizer ~/models/Qwen3-1.7B/tokenizer.json` on the Pi for exact counts.)

Task 100 drops from about 8,000 to about 480 tool-output tokens.

## Runs still to do

**Pi (latency, Q8_0, same 4 tasks as before):**

```bash
cd ~/long-context-tool-calling-agent && git pull
tmux new -s filt
MODEL=qwen3-1.7b-q8_0 TAG=q8_0 CACHE_ONLY=1 FILTER=1 bash scripts/pi_cache_quant_run.sh 2>&1 | tee results/pi_filter_runs.log
```

Compare with `results/pi_q8_0_fa0_t2_cache_think_*_cap500` (same model, no filter):

```bash
python3 -m harness.compare_runs --labels nofilter filter \
  --before results/pi_q8_0_fa0_t2_cache_think_*_cap500 \
  --after  results/pi_q8_0_fa0_t2_cache_think_*_cap500_filt --md results/compare_filter_pi.md
```

**GPU (accuracy, 18 test tasks x 3 seeds, FP16 as in the earlier seed runs):**

```bash
LLAMA_SERVER=~/llama.cpp/build-cuda/bin/llama-server MODEL=~/models/qwen3-1.7b-f16.gguf \
  bash scripts/gpu_filter_seeds.sh
```

Compare with `results/gpu_fp16_fa0_cache_think_18_tasks_seed0..2` (same, no filter):

```bash
python3 -m harness.compare_runs --labels nofilter filter \
  --before results/gpu_fp16_fa0_cache_think_18_tasks_seed? \
  --after  results/gpu_fp16_fa0_cache_think_18_tasks_filt_seed? --md results/compare_filter_gpu.md
```
