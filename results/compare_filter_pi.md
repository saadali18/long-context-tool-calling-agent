## Per task

| task | turns nofilter | turns filter | min nofilter | min filter | speed-up | max ctx nofilter | max ctx filter | prefilled nofilter | prefilled filter | tool chars nofilter | tool chars filter |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bfcl_100 | 2.0/2 | 2.0/2 | 22.9 | 7.5 | 3.04x | 11,520 | 3,864 | 11,520 | 3,864 | 8,079 | 558 |
| bfcl_104 | 0.0/2 | 0.0/2 | 24.7 | 11.1 | 2.22x | 5,419 | 3,587 | 5,419 | 3,587 | 3,543 | 246 |
| bfcl_132 | 1.0/2 | 1.0/2 | 40.8 | 6.4 | 6.39x | 15,105 | 4,050 | 15,105 | 4,050 | 8,014 | 493 |
| bfcl_143 | 1.0/4 | 1.0/4 | 18.1 | 18.0 | 1.00x | 4,137 | 4,137 | 4,137 | 4,137 | 375 | 375 |
| TOTAL |  |  | 106.5 | 43.1 | 2.47x |  |  | 36,181 | 15,638 |  |  |

## Summary

|  | nofilter | filter |
|---|---|---|
| run folders | 4 | 4 |
| sessions passed | 1/4 | 1/4 |
| per-turn accuracy (harness) | 40.0% | 40.0% |
| per-turn accuracy (BFCL official) | - | - |
| total session time (min, compared tasks) | 106.5 | 43.1 |
