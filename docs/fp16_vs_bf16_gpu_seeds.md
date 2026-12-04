# FP16 vs BF16: GPU seed runs (18 test tasks)

## FP16 results per seed

| Seed | Session success (official) | Per-turn acc. (official) | Per-turn acc. (harness) | Call recall | Call precision | Calls matched / expected | Sessions passed |
|---|---|---|---|---|---|---|---|
| 0 | 0.111 (2/18) | 0.683 | 0.583 | 0.739 | 0.718 | 51 / 69 | 100, a1_6 |
| 1 | 0.167 (3/18) | 0.742 | 0.645 | 0.746 | 0.697 | 53 / 71 | 100, 138, a1_6 |
| 2 | 0.111 (2/18) | 0.523 | 0.462 | 0.558 | 0.717 | 43 / 77 | 100, a1_6 |
| **Mean ± std** | **0.130 ± 0.032** | **0.649 ± 0.113** | **0.563 ± 0.094** | **0.681 ± 0.107** | **0.711 ± 0.012** | | |

| Seed | Prefill (tok/s) | Decode (tok/s) | Decode tokens | Total wall time (min) | Median warm time to first call (s) | Peak server RSS (MiB) |
|---|---|---|---|---|---|---|
| 0 | 5,413 | 46.3 | 85,353 | 34.6 | 7.9 | 7,708 |
| 1 | 5,423 | 47.2 | 93,846 | 37.4 | 7.5 | 6,893 |
| 2 | 6,267 | 50.2 | 76,467 | 28.1 | 5.2 | 7,877 |
| **Mean ± std** | **5,701 ± 490** | **47.9 ± 2.0** | | **33.4 ± 4.8** | | **7,493 ± 526** |

## BF16 results per seed

| Seed | Session success (official) | Per-turn acc. (official) | Per-turn acc. (harness) | Call recall | Call precision | Calls matched / expected | Sessions passed |
|---|---|---|---|---|---|---|---|
| 0 | 0.222 (4/18) | 0.733 | 0.650 | 0.783 | 0.750 | 54 / 69 | 100, 107, 146, a1_6 |
| 1 | 0.111 (2/18) | 0.613 | 0.532 | 0.676 | 0.649 | 48 / 71 | 100, a1_6 |
| 2 | 0.111 (2/18) | 0.656 | 0.557 | 0.690 | 0.710 | 49 / 71 | 100, 138 |
| **Mean ± std** | **0.148 ± 0.064** | **0.667 ± 0.061** | **0.580 ± 0.062** | **0.716 ± 0.058** | **0.703 ± 0.051** | | |

## FP16 vs BF16 (seed 0)

| Metric | BF16 | FP16 | Difference (FP16 − BF16) |
|---|---|---|---|
| Session success (official) | 0.222 (4/18) | 0.111 (2/18) | −0.111 |
| Per-turn accuracy (official) | 0.733 | 0.683 | −0.050 |
| Per-turn accuracy (harness) | 0.650 | 0.583 | −0.067 |
| Call recall | 0.783 | 0.739 | −0.044 |
| Call precision | 0.750 | 0.718 | −0.032 |
| Calls matched / expected | 54 / 69 | 51 / 69 | −3 |
| Prefill (tok/s, GPU) | 5,187 | 5,413 | +226 |
| Decode (tok/s, GPU) | 49.3 | 46.3 | −3.0 |
| Total wall time for 18 tasks (min) | 31.9 | 34.6 | +2.7 |
| Peak server RSS (MiB) | 8,403 | 7,708 | −695 |

## FP16 vs BF16 (seed 1)

| Metric | BF16 | FP16 | Difference (FP16 − BF16) |
|---|---|---|---|
| Session success (official) | 0.111 (2/18) | 0.167 (3/18) | +0.056 |
| Per-turn accuracy (official) | 0.613 | 0.742 | +0.129 |
| Per-turn accuracy (harness) | 0.532 | 0.645 | +0.113 |
| Call recall | 0.676 | 0.746 | +0.070 |
| Call precision | 0.649 | 0.697 | +0.048 |
| Calls matched / expected | 48 / 71 | 53 / 71 | +5 |
| Prefill (tok/s, GPU) | 5,636 | 5,423 | −213 |
| Decode (tok/s, GPU) | 50.1 | 47.2 | −2.9 |
| Total wall time for 18 tasks (min) | 31.2 | 37.4 | +6.2 |
| Peak server RSS (MiB) | 8,882 | 6,893 | −1,989 |

## FP16 vs BF16 (seed 2)

| Metric | BF16 | FP16 | Difference (FP16 − BF16) |
|---|---|---|---|
| Session success (official) | 0.111 (2/18) | 0.111 (2/18) | 0.000 |
| Per-turn accuracy (official) | 0.656 | 0.523 | −0.133 |
| Per-turn accuracy (harness) | 0.557 | 0.462 | −0.095 |
| Call recall | 0.690 | 0.558 | −0.132 |
| Call precision | 0.710 | 0.717 | +0.007 |
| Calls matched / expected | 49 / 71 | 43 / 77 | −6 |
| Prefill (tok/s, GPU) | 5,630 | 6,267 | +637 |
| Decode (tok/s, GPU) | 50.7 | 50.2 | −0.5 |
| Total wall time for 18 tasks (min) | 30.5 | 28.1 | −2.4 |
| Peak server RSS (MiB) | 8,511 | 7,877 | −634 |

## Reading the results

- FP16 scores lower than BF16 on seeds 0 and 2 and higher on seed 1. Averaged over the 3 seeds (see the mean ± std rows above), every accuracy difference is smaller than the seed-to-seed spread of either format. Accuracy is treated as unchanged by the switch.
- Task 100 passes on all 6 runs. a1_long_context_6 passes on 5 of 6. The other passing sessions differ between seeds, so they come from sampling, not from the number format.
- FP16 seed 2 made fewer calls (60 made for 77 expected, 23 missed), which explains its lower recall and per-turn accuracy.

