## Per task

| task | turns q8_0 | turns q4km_imatrix | min q8_0 | min q4km_imatrix | speed-up | max ctx q8_0 | max ctx q4km_imatrix | prefilled q8_0 | prefilled q4km_imatrix | tool chars q8_0 | tool chars q4km_imatrix |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bfcl_100 | 2.0/2 | 2.0/2 | 7.5 | 5.4 | 1.39x | 3,864 | 3,747 | 3,864 | 3,747 | 558 | 527 |
| bfcl_104 | 0.0/2 | 0.0/2 | 11.1 | 4.8 | 2.34x | 3,587 | 3,424 | 3,587 | 3,424 | 246 | 78 |
| bfcl_132 | 1.0/2 | 1.0/2 | 6.4 | 4.7 | 1.36x | 4,050 | 4,036 | 4,050 | 4,036 | 493 | 493 |
| bfcl_143 | 1.0/4 | 1.0/4 | 18.0 | 7.7 | 2.33x | 4,137 | 3,785 | 4,137 | 3,785 | 375 | 225 |
| TOTAL |  |  | 43.1 | 22.6 | 1.90x |  |  | 15,638 | 14,992 |  |  |

## Summary

|  | q8_0 | q4km_imatrix |
|---|---|---|
| run folders | 4 | 4 |
| sessions passed | 1/4 | 1/4 |
| per-turn accuracy (harness) | 40.0% | 40.0% |
| per-turn accuracy (BFCL official) | - | - |
| total session time (min, compared tasks) | 43.1 | 22.6 |
