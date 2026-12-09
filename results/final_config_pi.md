# Final configuration on the Pi (9 Dec 2026)

Qwen3-1.7B Q4_K_M + traces imatrix, llama.cpp `-t 2 -tb 4 -fa off`, 16k context, thinking on,
prompt caching on, tool-output filter on (Task 7). One seed (0). 18 test tasks (13 BFCL + 5 of ours).

| task | turns passed | session passed | minutes | max context (tokens) |
|---|---|---|---|---|
| BFCL 100 | 2/2 | yes | 5.4 | 3,747 |
| BFCL 104 | 0/2 | no | 4.8 | 3,424 |
| BFCL 107 | 5/5 | yes | 12.8 | 5,623 |
| BFCL 116 | 6/6 | yes | 10.3 | 4,838 |
| BFCL 118 | 2/5 | no | 8.3 | 3,993 |
| BFCL 120 | 0/3 | no | 13.1 | 4,423 |
| BFCL 127 | 2/4 | no | 7.6 | 4,370 |
| BFCL 131 | 5/7 | no | 16.3 | 5,772 |
| BFCL 132 | 1/2 | no | 4.7 | 4,036 |
| BFCL 138 | 3/5 | no | 20.3 | 5,725 |
| BFCL 143 | 1/4 | no | 7.7 | 3,785 |
| BFCL 145 | 1/5 | no | 10.3 | 4,523 |
| BFCL 146 | 2/4 | no | 8.7 | 4,488 |
| a1_long_context_1 | 2/4 | no | 8.7 | 4,559 |
| a1_long_context_2 | 4/4 | yes | 11.7 | 5,282 |
| a1_long_context_3 | 4/5 | no | 12.8 | 5,533 |
| a1_long_context_4 | 4/5 | no | 12.5 | 5,656 |
| a1_long_context_6 | 4/4 | yes | 17.6 | 6,359 |
| **total** | **48/76 (63.2%)** | **5/18** | **194 (3.2 h)** | **max 6,359** |

No session came near the 16k limit (largest 6,359 tokens). Made from the run folders with
`harness.compare_runs --json`. Single seed on the Pi; the GPU seed runs give the spread.
