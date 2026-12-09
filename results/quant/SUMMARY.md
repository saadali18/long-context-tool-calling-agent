# Quantization study: Qwen3-1.7B (Task 5)

llama.cpp `efbf6e80a` (same commit as the Pi). Host runs on Kaggle GPU; the numbers below are accuracy and quality only, speed and memory are measured on the Pi.
Build: `version: 0.9.0-dev (build 12115, commit efbf6e80a)`, FlashAttention K-V pairs ['f16-f16', 'q8_0-q8_0', 'q8_0-q4_0', 'f16-q4_0', 'q4_0-q4_0'].
Calibration traces: 16 trace-split tasks, 696,487 characters; held-out evaluation traces: ['a1_long_context_5', 'multi_turn_long_context_101', 'multi_turn_long_context_108', 'multi_turn_long_context_121', 'multi_turn_long_context_137'] (145,838 characters); renderer ['llama-server /apply-template'].
Importance matrix `traces`: 400 chunks of 512 tokens from `calib_traces.txt`.
Importance matrix `generic`: 400 chunks of 512 tokens from `calib_generic.txt`.

## 1. Weight formats against F16 (KL divergence, lower is better)

KLD = mean KL divergence of the next-token distribution from the F16 model; top-1 = share of tokens where both pick the same top token. Trace text = held-out trace-split sessions; generic = WikiText-2 test.

| Format | imatrix | MiB | BPW | KLD traces | KLD p99 traces | top-1 % traces | KLD generic | top-1 % generic |
|---|---|---|---|---|---|---|---|---|
| Q8_0 | none | 2059.1 | 8.50 | 0.0009 | 0.0152 | 91.91 | 0.0041 | 96.75 |
| Q6_K | generic | 1589.8 | 6.56 | 0.0027 | 0.0460 | 90.98 | 0.0118 | 95.15 |
| Q6_K | none | 1589.8 | 6.56 | 0.0035 | 0.0494 | 90.84 | 0.0143 | 94.66 |
| Q6_K | traces | 1589.8 | 6.56 | 0.0025 | 0.0400 | 90.85 | 0.0123 | 94.89 |
| Q5_K_M | generic | 1398.0 | 5.77 | 0.0048 | 0.0889 | 90.40 | 0.0200 | 93.82 |
| Q5_K_M | none | 1398.0 | 5.77 | 0.0103 | 0.1623 | 90.32 | 0.0349 | 92.16 |
| Q5_K_M | traces | 1398.0 | 5.77 | 0.0052 | 0.0860 | 90.90 | 0.0209 | 93.66 |
| mixed | generic | 1387.7 | n/a | 0.0084 | 0.1499 | 88.11 | 0.0408 | 91.30 |
| Q4_K_M | generic | 1217.3 | 5.03 | 0.0131 | 0.2505 | 88.95 | 0.0571 | 90.09 |
| Q4_K_M | none | 1217.3 | 5.03 | 0.0330 | 0.6460 | 87.89 | 0.1131 | 87.32 |
| Q4_K_M | traces | 1217.3 | 5.03 | 0.0134 | 0.2421 | 89.44 | 0.0599 | 89.68 |
| IQ4_NL | none | 1171.3 | 4.84 | 0.0346 | 0.7918 | 84.11 | 0.1518 | 84.44 |
| Q4_0 | generic | 1169.1 | 4.83 | 0.0318 | 0.6593 | 80.91 | 0.1281 | 84.93 |
| Q4_0 | traces | 1169.1 | 4.83 | 0.0317 | 0.6824 | 84.15 | 0.1351 | 84.79 |
| IQ4_NL | generic | 1166.8 | 4.82 | 0.0192 | 0.3148 | 89.25 | 0.0846 | 88.41 |
| IQ4_NL | traces | 1166.8 | 4.82 | 0.0178 | 0.2675 | 88.84 | 0.0910 | 87.92 |
| Q4_0 | none | 1166.8 | 4.82 | 0.0432 | 0.8945 | 82.82 | 0.2106 | 81.40 |
| IQ4_XS | none | 1121.2 | 4.63 | 0.0379 | 0.6924 | 84.81 | 0.1544 | 84.27 |
| IQ4_XS | generic | 1115.5 | 4.61 | 0.0196 | 0.3493 | 89.22 | 0.0818 | 88.12 |
| IQ4_XS | traces | 1115.5 | 4.61 | 0.0179 | 0.2666 | 88.93 | 0.0906 | 87.46 |
| Q3_K_M | generic | 1017.9 | 4.20 | 0.0456 | 0.8681 | 85.00 | 0.1809 | 82.59 |
| Q3_K_M | none | 1017.9 | 4.20 | 0.1127 | 2.5846 | 78.43 | 0.4709 | 73.11 |
| Q3_K_M | traces | 1017.9 | 4.20 | 0.0377 | 0.7841 | 83.54 | 0.1923 | 81.79 |

## 2. Importance matrix: own traces against generic text

Same format, same number of 512-token chunks; only the calibration text differs.

| Format | traces text: none | generic | traces | generic text: none | generic | traces |
|---|---|---|---|---|---|---|
| Q8_0 | 0.0009 | n/a | n/a | 0.0041 | n/a | n/a |
| Q6_K | 0.0035 | 0.0027 | 0.0025 | 0.0143 | 0.0118 | 0.0123 |
| Q5_K_M | 0.0103 | 0.0048 | 0.0052 | 0.0349 | 0.0200 | 0.0209 |
| Q4_K_M | 0.0330 | 0.0131 | 0.0134 | 0.1131 | 0.0571 | 0.0599 |
| Q4_0 | 0.0432 | 0.0318 | 0.0317 | 0.2106 | 0.1281 | 0.1351 |
| IQ4_NL | 0.0346 | 0.0192 | 0.0178 | 0.1518 | 0.0846 | 0.0910 |
| IQ4_XS | 0.0379 | 0.0196 | 0.0179 | 0.1544 | 0.0818 | 0.0906 |
| Q3_K_M | 0.1127 | 0.0456 | 0.0377 | 0.4709 | 0.1809 | 0.1923 |

## 3. Sensitivity: one tensor group raised from Q4_K_M to Q8_0

Base: Q4_K_M with the `generic` importance matrix, 1217.3 MiB.

| Group | MiB | KLD traces | KLD drop | MiB added | drop per MiB | in recipe |
|---|---|---|---|---|---|---|
| layer_18 | 1237.7 | 0.0109 | 0.0021 | 20.4 | 0.000105 | yes |
| layer_0 | 1237.7 | 0.0109 | 0.0021 | 20.4 | 0.000105 | yes |
| layer_11 | 1237.7 | 0.0110 | 0.0021 | 20.4 | 0.000103 | yes |
| layer_17 | 1237.7 | 0.0111 | 0.0020 | 20.4 | 0.000099 | yes |
| layer_3 | 1237.7 | 0.0111 | 0.0020 | 20.4 | 0.000098 | yes |
| layer_12 | 1237.7 | 0.0112 | 0.0019 | 20.4 | 0.000092 | yes |
| layer_2 | 1237.7 | 0.0113 | 0.0018 | 20.4 | 0.000087 | yes |
| layer_13 | 1237.7 | 0.0113 | 0.0018 | 20.4 | 0.000086 | yes |
| layer_4 | 1237.7 | 0.0113 | 0.0018 | 20.4 | 0.000086 |  |
| layer_15 | 1237.7 | 0.0113 | 0.0017 | 20.4 | 0.000085 |  |
| layer_9 | 1237.7 | 0.0115 | 0.0016 | 20.4 | 0.000077 |  |
| layer_10 | 1237.7 | 0.0115 | 0.0016 | 20.4 | 0.000076 |  |
| layer_16 | 1237.7 | 0.0116 | 0.0015 | 20.4 | 0.000074 |  |
| layer_19 | 1237.7 | 0.0116 | 0.0015 | 20.4 | 0.000073 |  |
| layer_6 | 1237.7 | 0.0118 | 0.0012 | 20.4 | 0.000061 |  |
| layer_8 | 1237.7 | 0.0119 | 0.0012 | 20.4 | 0.000058 |  |
| layer_14 | 1237.7 | 0.0119 | 0.0011 | 20.4 | 0.000056 |  |
| attn_v | 1238.1 | 0.0121 | 0.0009 | 20.8 | 0.000045 |  |
| layer_1 | 1237.7 | 0.0123 | 0.0008 | 20.4 | 0.000039 |  |
| attn_k | 1245.3 | 0.0121 | 0.0010 | 28.0 | 0.000036 |  |
| layer_5 | 1237.7 | 0.0124 | 0.0007 | 20.4 | 0.000034 |  |
| layer_20 | 1237.7 | 0.0126 | 0.0005 | 20.4 | 0.000024 |  |
| attn_q | 1273.3 | 0.0119 | 0.0012 | 56.0 | 0.000021 |  |
| ffn_up | 1385.3 | 0.0099 | 0.0032 | 168.0 | 0.000019 |  |
| layer_26 | 1237.7 | 0.0127 | 0.0004 | 20.4 | 0.000019 |  |
| ffn_down | 1342.0 | 0.0116 | 0.0015 | 124.7 | 0.000012 |  |
| ffn_gate | 1385.3 | 0.0112 | 0.0018 | 168.0 | 0.000011 |  |
| layer_22 | 1237.7 | 0.0129 | 0.0002 | 20.4 | 0.000008 |  |
| layer_25 | 1237.7 | 0.0129 | 0.0002 | 20.4 | 0.000008 |  |
| layer_21 | 1237.7 | 0.0130 | 0.0001 | 20.4 | 0.000005 |  |
| attn_output | 1273.3 | 0.0129 | 0.0002 | 56.0 | 0.000003 |  |
| layer_24 | 1237.7 | 0.0130 | 0.0001 | 20.4 | 0.000003 |  |
| token_embd | 1365.7 | 0.0127 | 0.0004 | 148.4 | 0.000002 |  |
| layer_27 | 1237.7 | 0.0130 | 0.0000 | 20.4 | 0.000002 |  |
| layer_7 | 1237.7 | 0.0130 | 0.0000 | 20.4 | 0.000002 |  |
| layer_23 | 1237.7 | 0.0133 | n/a | n/a | n/a |  |

Recipe (budget = uniform Q5_K_M size, 1398.0 MiB): `layer_18, layer_0, layer_11, layer_17, layer_3, layer_12, layer_2, layer_13`. Tensor-type file: `artifacts/recipe_mixed_tensor_types.txt`.

| Model | MiB | KLD traces | top-1 % traces | KLD generic |
|---|---|---|---|---|
| Q4_K_M | 1217.3 | 0.0131 | 88.95 | 0.0571 |
| mixed | 1387.7 | 0.0084 | 88.11 | 0.0408 |
| Q5_K_M | 1398.0 | 0.0048 | 90.40 | 0.0200 |

## 4. KV cache types at long context (8k-token windows of held-out traces)

Reference: F16 weights with an F16 cache. Cache size from 2 x L x Hkv x dh x bytes (28 x 8 x 128).

| Weights | K/V | KiB/token | GiB at 16k | GiB at 32k | KLD | KLD p99 | top-1 % |
|---|---|---|---|---|---|---|---|
| f16 | f16/q4_0 | 71.8 | 1.12 | 2.24 | 0.0008 | 0.0095 | 86.67 |
| f16 | q8_0/q8_0 | 59.5 | 0.93 | 1.86 | 0.0003 | 0.0026 | 90.51 |
| f16 | q8_0/q4_0 | 45.5 | 0.71 | 1.42 | 0.0008 | 0.0090 | 87.10 |
| f16 | q4_0/q4_0 | 31.5 | 0.49 | 0.98 | 0.1565 | 2.4002 | 73.84 |
| q4_k_m-traces | f16/f16 | 112.0 | 1.75 | 3.50 | 0.0041 | 0.0564 | 83.54 |
| q4_k_m-traces | f16/q4_0 | 71.8 | 1.12 | 2.24 | 0.0047 | 0.0775 | 83.65 |
| q4_k_m-traces | q8_0/q8_0 | 59.5 | 0.93 | 1.86 | 0.0042 | 0.0607 | 83.36 |
| q4_k_m-traces | q8_0/q4_0 | 45.5 | 0.71 | 1.42 | 0.0052 | 0.0698 | 83.65 |
| q4_k_m-traces | q4_0/q4_0 | 31.5 | 0.49 | 0.98 | 0.2261 | 2.4961 | 71.46 |

## 5. Task metrics on the test split (18 tasks, thinking on, mean ± sd over seeds)

Early detail = sessions passed of the three early-detail long tasks (a1_1, a1_4, a1_6), summed over seeds. Aborted = sessions stopped by the server, almost always a request longer than the context.

| Config | seeds | Session success | Per-turn acc. | Call recall | Call precision | Call validity | Early detail | Aborted | Decode tokens / request |
|---|---|---|---|---|---|---|---|---|---|
| f16 | 3 | 0.130 ± 0.032 | 0.694 ± 0.022 | 0.742 ± 0.011 | 0.745 ± 0.023 | 1.000 ± 0.000 | 4/9 | 21 | 756.770 ± 17.890 |
| q8_0 | 3 | 0.148 ± 0.032 | 0.691 ± 0.003 | 0.696 ± 0.047 | 0.742 ± 0.023 | 1.000 ± 0.000 | 3/9 | 18 | 748.546 ± 48.112 |
| q4_k_m | 3 | 0.111 ± 0.056 | 0.616 ± 0.023 | 0.705 ± 0.065 | 0.671 ± 0.045 | 1.000 ± 0.000 | 3/9 | 19 | 706.834 ± 30.984 |
| q4_k_m-generic | 3 | 0.130 ± 0.032 | 0.660 ± 0.072 | 0.683 ± 0.052 | 0.750 ± 0.033 | 0.995 ± 0.009 | 2/9 | 16 | 627.530 ± 42.305 |
| q4_k_m-traces | 3 | 0.148 ± 0.032 | 0.653 ± 0.065 | 0.686 ± 0.067 | 0.793 ± 0.055 | 1.000 ± 0.000 | 2/9 | 18 | 696.789 ± 34.735 |
| mixed | 3 | 0.130 ± 0.032 | 0.647 ± 0.070 | 0.658 ± 0.016 | 0.672 ± 0.048 | 0.996 ± 0.007 | 4/9 | 18 | 706.206 ± 65.670 |
| q4_k_m-traces__kv-q8_0-q8_0 | 3 | 0.111 ± 0.056 | 0.610 ± 0.042 | 0.649 ± 0.043 | 0.560 ± 0.263 | 1.000 ± 0.000 | 2/9 | 17 | 714.609 ± 20.871 |
| q4_k_m-traces__kv-q8_0-q4_0 | 3 | 0.074 ± 0.064 | 0.593 ± 0.029 | 0.637 ± 0.018 | 0.748 ± 0.039 | 1.000 ± 0.000 | 2/9 | 16 | 716.754 ± 55.382 |
| q4_k_m-traces__kv-q8_0-q8_0-c32k | 3 | 0.204 ± 0.032 | 0.608 ± 0.021 | 0.637 ± 0.026 | 0.619 ± 0.279 | 1.000 ± 0.000 | 3/9 | 2 | 778.374 ± 22.470 |
| q4_0-traces | 3 | 0.056 ± 0.056 | 0.547 ± 0.049 | 0.556 ± 0.024 | 0.666 ± 0.037 | 1.000 ± 0.000 | 2/9 | 20 | 677.995 ± 91.279 |
| q4_k_m-traces__kv-q4_0-q4_0 | 3 | 0.000 ± 0.000 | 0.319 ± 0.017 | 0.375 ± 0.028 | 0.245 ± 0.148 | 0.993 ± 0.007 | 0/9 | 19 | 429.674 ± 117.283 |

### Memory on the Pi implied by each configuration (estimate; measure with quant/pi_quant_bench.sh)

| Config | Weights MiB | Context | KV MiB | Total MiB |
|---|---|---|---|---|
| f16 | 3871 | 16384 | 1792 | 5813 |
| q8_0 | 2059 | 16384 | 1792 | 4001 |
| q4_k_m | 1217 | 16384 | 1792 | 3159 |
| q4_k_m-generic | 1217 | 16384 | 1792 | 3159 |
| q4_k_m-traces | 1217 | 16384 | 1792 | 3159 |
| mixed | 1388 | 16384 | 1792 | 3330 |
| q4_k_m-traces__kv-q8_0-q8_0 | 1217 | 16384 | 952 | 2319 |
| q4_k_m-traces__kv-q8_0-q4_0 | 1217 | 16384 | 728 | 2095 |
| q4_k_m-traces__kv-q8_0-q8_0-c32k | 1217 | 32768 | 1904 | 3271 |
| q4_0-traces | 1169 | 16384 | 1792 | 3111 |
| q4_k_m-traces__kv-q4_0-q4_0 | 1217 | 16384 | 504 | 1871 |

