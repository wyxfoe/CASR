## Table 2. UniVTAC Grasp Classify. Official development outcomes after the native pre-grasp.

| Method | Success | Rough | Plain | Bal. first | Continuous | MAE |
|---|---:|---:|---:|---:|---:|---:|
| ACT-RGB | 5/5 | 3/3 | 2/2 | 100.0% | 4/5 | 0.606 |
| DP-RGB | 4/5 | 2/3 | 2/2 | 66.7% | 4/5 | 0.382 |
| ACT-Tactile | 5/5 | 3/3 | 2/2 | 100.0% | 4/5 | 0.561 |
| DP-Tactile | 5/5 | 3/3 | 2/2 | 100.0% | 5/5 | 0.403 |
| Vision | 2/5 | 0/3 | 2/2 | 50.0% | 5/5 | 0.229 |
| Parallel | 3/5 | 1/3 | 2/2 | 66.7% | 5/5 | 0.379 |
| CASR | 3/5 | 1/3 | 2/2 | 66.7% | 5/5 | 0.382 |

- Training seed 0, development scenes 8800 to 8804. Rough and Plain count official successes. Bal. first averages the two class rates for reaching the correct pad first under the full pose predicate. Non-arrivals count as misses. A later correction can still yield official success.
- Continuous counts episodes meeting the frozen whole-trajectory limits. MAE is the median episode mean absolute error between the seven arm targets and the next measured joints (mrad). The control rate is 60 Hz with an eight-command prefix. DP starts at output index 1. Scene identifiers match across methods but pre-grasp joint states can differ.
- RGB denotes two RGB views plus proprioception. Vision, Parallel and CASR use the S3 state input.
- Continuity requires second-boundary rewrite, command jump and second-block MAE at most 20, 25 and 1 mrad. Whole-episode limits on maximum rewrite, maximum jump, maximum step MAE and mean MAE are 50, 50, 5 and 1.1 mrad.
- Tactile variants add both finger images. ACT uses separate finger backbones. DP retains the shared image encoder and adds ordered conditioning features.
