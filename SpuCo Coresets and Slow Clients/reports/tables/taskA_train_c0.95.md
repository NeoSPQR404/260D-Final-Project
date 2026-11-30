Corr 0.95; equal-step protocol (every run takes the SGD steps of 20 full-data epochs); 1-epoch warm-up; test metrics at the best-validation-WGA checkpoint.

| Method | Budget | seeds | WGA (%) | Minority acc. (%) | Avg acc. (%) | # minority examples kept |
|---|---|---|---|---|---|---|
| ERM (full data) | 100% | 3 | 76.6 ± 6.7 | 90.8 ± 1.8 | 92.6 ± 1.4 | all |
| SPARE (full data) | 100% | 2 | 89.4 ± 0.7 | 95.5 ± 0.2 | 96.1 ± 0.2 | all |
| Random + SPARE | 2% | 2 | 0.0 ± 0.0 | 46.5 ± 0.6 | 56.5 ± 0.3 | 51 ± 4 |
| CRAIG + SPARE | 2% | 2 | 62.3 ± 3.4 | 83.8 ± 0.1 | 85.9 ± 0.1 | 380 ± 120 |
| Strat. random (equal) | 2% | 2 | 78.1 ± 6.5 | 90.9 ± 0.3 | 90.7 ± 0.9 | 745 ± 31 |
| GC-FL (equal) [ours] | 2% | 2 | 82.8 ± 0.9 | 90.6 ± 0.2 | 90.8 ± 0.1 | 745 ± 30 |
| Random + SPARE | 5% | 2 | 35.7 ± 22.9 | 67.0 ± 5.1 | 73.0 ± 4.2 | 128 ± 12 |
| CRAIG + SPARE | 5% | 2 | 81.2 ± 0.9 | 91.3 ± 0.2 | 92.5 ± 0.3 | 897 ± 287 |
| Strat. random (equal) | 5% | 2 | 90.2 ± 1.4 | 95.1 ± 0.1 | 95.0 ± 0.5 | 1862 ± 78 |
| GC-FL (equal) [ours] | 5% | 2 | 90.5 ± 0.6 | 94.4 ± 0.4 | 94.4 ± 0.5 | 1874 ± 60 |
