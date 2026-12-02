Corr 0.95; equal-step protocol (every run takes the SGD steps of 20 full-data epochs); 1-epoch warm-up; test metrics at the best-validation-WGA checkpoint.

| Method | Budget | seeds | WGA (%) | Minority acc. (%) | Avg acc. (%) | # minority examples kept |
|---|---|---|---|---|---|---|
| ERM (full data) | 100% | 3 | 76.6 ± 6.7 | 90.8 ± 1.8 | 92.6 ± 1.4 | all |
| SPARE (full data) | 100% | 2 | 89.4 ± 0.7 | 95.5 ± 0.2 | 96.1 ± 0.2 | all |
| Random + SPARE | 2% | 3 | 1.0 ± 1.7 | 48.6 ± 3.6 | 58.2 ± 2.9 | 52 ± 3 |
| CRAIG + SPARE | 2% | 3 | 63.8 ± 3.5 | 84.2 ± 0.7 | 86.1 ± 0.4 | 381 ± 85 |
| Strat. random (equal) | 2% | 3 | 79.1 ± 4.9 | 91.2 ± 0.5 | 90.8 ± 0.7 | 751 ± 24 |
| GC-FL (equal) [ours] | 2% | 3 | 82.3 ± 1.0 | 90.8 ± 0.4 | 90.8 ± 0.2 | 749 ± 22 |
| Random + SPARE | 5% | 2 | 35.7 ± 22.9 | 67.0 ± 5.1 | 73.0 ± 4.2 | 128 ± 12 |
| CRAIG + SPARE | 5% | 2 | 81.2 ± 0.9 | 91.3 ± 0.2 | 92.5 ± 0.3 | 897 ± 287 |
| Strat. random (equal) | 5% | 2 | 90.2 ± 1.4 | 95.1 ± 0.1 | 95.0 ± 0.5 | 1862 ± 78 |
| GC-FL (equal) [ours] | 5% | 2 | 90.5 ± 0.6 | 94.4 ± 0.4 | 94.4 ± 0.5 | 1874 ± 60 |
