Corr 0.99; equal-step protocol (every run takes the SGD steps of 20 full-data epochs); 1-epoch warm-up; test metrics at the best-validation-WGA checkpoint.

| Method | Budget | seeds | WGA (%) | Minority acc. (%) | Avg acc. (%) | # minority examples kept |
|---|---|---|---|---|---|---|
| ERM (full data) | 100% | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20.0 ± 0.0 | all |
| SPARE (full data) | 100% | 2 | 70.6 ± 1.9 | 88.6 ± 1.4 | 90.2 ± 1.5 | all |
| Random + SPARE | 5% | 2 | 0.4 ± 0.5 | 25.8 ± 3.9 | 40.4 ± 3.1 | 30 ± 5 |
| CRAIG + SPARE | 5% | 2 | 52.8 ± 8.1 | 79.7 ± 3.1 | 83.2 ± 2.3 | 237 ± 27 |
| EPIC | 5% | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20.0 ± 0.0 | 104 ± 29 |
| EPIC + SPARE | 5% | 2 | 21.6 ± 28.1 | 65.5 ± 12.5 | 71.8 ± 10.2 | 104 ± 29 |
| Strat. random (equal) | 5% | 2 | 69.8 ± 0.4 | 89.0 ± 0.3 | 90.2 ± 0.2 | 483 ± 0 |
| GC-FL (equal) [ours] | 5% | 2 | 62.2 ± 11.2 | 87.3 ± 1.7 | 88.7 ± 1.5 | 483 ± 0 |
| Random + SPARE | 10% | 2 | 12.1 ± 14.6 | 44.9 ± 11.9 | 55.5 ± 9.2 | 48 ± 12 |
| CRAIG + SPARE | 10% | 2 | 55.3 ± 6.1 | 83.7 ± 1.5 | 86.4 ± 1.4 | 308 ± 13 |
| EPIC | 10% | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20.0 ± 0.0 | 88 ± 13 |
| EPIC + SPARE | 10% | 2 | 18.3 ± 25.8 | 53.3 ± 7.0 | 62.5 ± 5.6 | 88 ± 13 |
| Strat. random (equal) | 10% | 2 | 72.6 ± 7.7 | 88.0 ± 1.7 | 89.6 ± 0.8 | 483 ± 0 |
| GC-FL (equal) [ours] | 10% | 2 | 56.4 ± 5.7 | 86.8 ± 0.6 | 88.3 ± 0.8 | 483 ± 0 |
