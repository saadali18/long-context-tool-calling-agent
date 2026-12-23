# Task 6 pruning sweep (test split, seed 0, filter + prompt caching, -fa off)

| model | layers | chosen by | dropped | held-out ppl | Q4_K_M size | turn acc (seed 0) | sessions | calls matched |
|---|---|---|---|---|---|---|---|---|
| 4B, not pruned (baseline) | 36 | - | - | - | 2.32 GiB | 0.842 | 11/18 | 80/90 |
| pruned 2 (6% of layers), no repair | 34 | bi | [31, 32] | 1.077 -> 1.658 | 2.21 GiB | 0.750 | 8/18 | 72/90 |
| pruned 4 (11% of layers), no repair | 32 | bi | [26, 30, 31, 32] | 1.077 -> 2.849 | 2.10 GiB | 0.421 | 1/18 | 42/90 |
| pruned 6 (17% of layers), no repair | 30 | bi | [26, 27, 30, 31, 32, 33] | 1.077 -> 4.529 | 1.98 GiB | 0.197 | 0/18 | 22/81 |
| pruned 8 (22% of layers), no repair | 28 | bi | [26, 27, 28, 29, 30, 31, 32, 33] | 1.077 -> 10.564 | 1.88 GiB | 0.000 | 0/18 | 0/90 |

Baseline over 3 seeds: 0.829 ± 0.013 per turn, 30/54 sessions over seeds 0-2. One seed varies by about ±0.013 per turn, so a level within ~0.03 of the baseline row has not clearly lost accuracy.
Expected Pi decode gain is at most about the share of layers removed (decode is memory-bound); measure it with scripts/pi_bench_pruned.sh.
