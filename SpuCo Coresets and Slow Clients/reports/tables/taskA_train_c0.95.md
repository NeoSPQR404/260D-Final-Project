Corr 0.95; equal-step protocol (every run takes the SGD steps of 20 full-data epochs); 1-epoch warm-up; test metrics at the best-validation-WGA checkpoint (ties go to the earliest checkpoint); final-epoch WGA uses no model selection.

| Method | Budget | seeds | WGA (%) | Minority acc. (%) | Avg acc. (%) | Final-epoch WGA (%) | # minority examples kept |
|---|---|---|---|---|---|---|---|
| ERM (full data) | 100% | 3 | 76.6 ± 6.7 | 90.8 ± 1.8 | 92.6 ± 1.4 | 67.9 ± 10.0 | all |
| SPARE (full data) | 100% | 3 | 86.8 ± 4.5 | 95.4 ± 0.2 | 96.1 ± 0.2 | 87.5 ± 2.8 | all |
| Random + SPARE | 2% | 3 | 1.0 ± 1.7 | 48.6 ± 3.6 | 58.2 ± 2.9 | 0.5 ± 0.9 | 52 ± 3 |
| CRAIG + SPARE | 2% | 3 | 63.8 ± 3.5 | 84.2 ± 0.7 | 86.1 ± 0.4 | 64.1 ± 8.4 | 381 ± 85 |
| Strat. random (equal) | 2% | 3 | 79.1 ± 4.9 | 91.2 ± 0.5 | 90.8 ± 0.7 | 82.3 ± 1.0 | 751 ± 24 |
| GC-FL (equal) [ours] | 2% | 3 | 82.3 ± 1.0 | 90.8 ± 0.4 | 90.8 ± 0.2 | 82.3 ± 1.4 | 749 ± 22 |
| Oracle GC-FL (true groups) | 2% | 3 | 82.1 ± 3.7 | 91.3 ± 0.7 | 91.3 ± 1.0 | 83.3 ± 3.6 | 768 ± 0 |
| Random + SPARE | 5% | 3 | 38.8 ± 17.1 | 69.3 ± 5.3 | 74.9 ± 4.4 | 37.3 ± 17.5 | 127 ± 9 |
| CRAIG + SPARE | 5% | 3 | 80.0 ± 2.2 | 91.3 ± 0.2 | 92.3 ± 0.4 | 80.5 ± 2.8 | 883 ± 205 |
| Strat. random (equal) | 5% | 3 | 90.3 ± 1.0 | 94.9 ± 0.3 | 94.9 ± 0.4 | 90.4 ± 1.3 | 1876 ± 61 |
| GC-FL (equal) [ours] | 5% | 3 | 89.6 ± 1.6 | 94.3 ± 0.4 | 94.2 ± 0.5 | 90.3 ± 1.4 | 1886 ± 47 |
