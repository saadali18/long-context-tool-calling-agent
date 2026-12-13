# Task 6 on Kaggle (2 x T4): pruning sweep, then distillation repair

Notebook: `lora/task6_kaggle.ipynb`. Two runs, each under Kaggle's 12-hour limit.

## Before the first run

1. **Kaggle account.** It must be phone-verified, or the GPU and Internet options stay greyed out.
2. **Import the notebook.** Go to kaggle.com → Code → New Notebook → File → Import Notebook, and upload `lora/task6_kaggle.ipynb`.
3. **Settings (right panel).** Set **Accelerator** to **GPU T4 x2** and turn **Internet** on.
4. **Repo access.** If the GitHub repo is private, create a token with read access to the repo. Save it under Add-ons → Secrets with the name `GITHUB_TOKEN`, and tick it for this notebook. A public repo needs no token.
5. **Traces (saves 2–4 hours).** The pipeline trains on traces from the full 4B on the dev tasks, in `outputs/lora/results/lora_traces_qwen3-4b/`. Eman already has these on her PC.
   - Ask her to zip that folder and upload it as a private Kaggle dataset.
   - Attach the dataset to the notebook (Add Input → Datasets).
   - The notebook copies it in, and the `traces` step then skips the seeds that are already done.
   - Without it, `traces` regenerates them on the T4s.

## Run 1: the sweep (`RUN = "sweep"`)

Plan: `setup → traces → data → prune_sweep`.

What it does:
- **`setup`:** packages, BFCL, llama.cpp built for the T4 (about 30 min the first time; the binaries are cached in the output for later runs), Qwen3-4B download and F16 GGUF.
- **`data`:** the training set from the traces (dev tasks only).
- **`prune_sweep`:** for 2, 4, 6 and 8 layers, it does three things:
  - Scores the layers on the model's own answer tokens (thinking and tool calls).
  - Builds two candidates: the ShortGPT per-layer pick and the best run of consecutive layers. It keeps the one with lower perplexity on held-out answer tokens.
  - Writes a pruned Q4_K_M with its own traces imatrix and checks that llama-server loads it.
- **Scoring:** then it scores every level on the 18 test tasks with seed 0, one level per GPU, and writes `prune_sweep.md`.

**How to start it.** Click Save Version → **Save & Run All (Commit)**. It keeps running after you close the browser.

**When it finishes.** The version's **Output** tab has:
- `prune_sweep.md`: the table of levels against the unpruned 4B.
- `prune<N>_info.json`: which layers were dropped and why.
- `task6_outputs.tar`: everything else, for run 2.

**Picking the level for run 2.** One seed varies by about ±0.013 per turn.
- Pick the **largest** level whose seed-0 turn accuracy is within about 0.10 of the baseline row (0.842). The repair can recover that much.
- If every level falls far below that, pick 2.
- Write down the reason; it goes in the report.

## Run 2: the repair (`RUN = "repair"`, `PRUNE_N = <your level>`)

1. **Add run 1's output as input.** In the editor, use Add Input → Your Work → this notebook → the run 1 version. The restore cell unpacks `task6_outputs.tar` from it, so nothing is rebuilt.
2. **Set `RUN = "repair"` and `PRUNE_N`.** `KD_ALPHA = 0.5` mixes normal fine-tuning and distillation equally; leave it unless you have a reason to change it.
3. **Save & Run All.** Plan: `setup → traces → data → prune → prune_score → train → quantize → score`. What each step does:
   - **`prune`:** rebuilds the pruned HF model with exactly the layers from run 1 (it reads `prune<N>_info.json`).
   - **`prune_score`:** adds seeds 1 and 2 for the pruned-only model. Seed 0 is reused from run 1.
   - **`train`:** LoRA repair by distillation. The student (pruned model) trains on GPU 0, and the teacher (full 4B) runs frozen on GPU 1. The loss is half cross-entropy on the correct tokens and half KL divergence to the teacher's full next-token distribution.
   - **`quantize`:** merges the adapter, recomputes the traces imatrix on the merged model, and quantizes to Q4_K_M.
   - **`score`:** the repaired model on the 18 test tasks × 3 seeds.

**Results:**
- `task6_outputs.tar` → `lora/models/qwen3-4b-lora-r16-prune<N>-kd-q4_k_m.gguf`: the file for the Pi.
- `lora/models/qwen3-4b-prune<N>-q4_k_m.gguf`: pruned without repair, also for the Pi.
- `lora/results/lora_eval/`: all score folders. Push these to the repo for the report.
- The last notebook cell prints the 3-seed comparison table.

## On the Pi

Copy the pruned GGUFs to `~/models/`. Then run, detached:

```bash
nohup bash scripts/pi_bench_pruned.sh > results/bench_pruned.log 2>&1 < /dev/null & disown
```

It benchmarks the unpruned 4B and each pruned file:
- decode with `-t 2` at 0 and 4096 tokens of context
- prefill with `-t 4`

It waits until the SoC is below 60 °C before each file. Full Pi sessions are needed only for the version you keep.

## If something fails

- **Out of GPU memory in `train`:** set `EXTRA_ENV = {"MAX_LEN": "6144"}`. That drops the longest examples; the dry run prints how many.
- **"loss was not finite 3 times":** fp16 overflow on the T4. Try `KD_ALPHA = 1.0` (pure distillation is smoother) or a lower learning rate: `EXTRA_ENV = {"TRAIN_ARGS": "--rank 16 --alpha 32 --lr 5e-5 --epochs 2 --grad-accum 8"}`.
- **`llama-imatrix` out of memory:** `EXTRA_ENV = {"IMATRIX_NGL": "20"}` keeps part of the model on the CPU.
- **The run hit 12 hours:** the save cell still writes the tar. Attach it to a new version and run the same plan again; finished steps and seeds are skipped.
- **The notebook log stops updating while the run continues:** that's normal in commit mode. The full log appears in the version's Logs tab when it ends.
