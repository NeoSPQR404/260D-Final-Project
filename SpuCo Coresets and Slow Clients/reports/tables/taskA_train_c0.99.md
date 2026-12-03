Corr 0.99; equal-step protocol (every run takes the SGD steps of 20 full-data epochs); 1-epoch warm-up; test metrics at the best-validation-WGA checkpoint (ties go to the earliest checkpoint); final-epoch WGA uses no model selection.

| Method | Budget | seeds | WGA (%) | Minority acc. (%) | Avg acc. (%) | Final-epoch WGA (%) | # minority examples kept |
|---|---|---|---|---|---|---|---|
| ERM (full data) | 100% | 3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20.0 ± 0.0 | 11.3 ± 4.2 | all |
| SPARE (full data) | 100% | 3 | 69.3 ± 2.7 | 88.2 ± 1.2 | 90.0 ± 1.2 | 62.0 ± 6.9 | all |
| Random + SPARE | 5% | 3 | 0.2 ± 0.4 | 24.4 ± 3.6 | 39.3 ± 2.9 | 0.4 ± 0.7 | 28 ± 4 |
| CRAIG + SPARE | 5% | 3 | 45.5 ± 13.8 | 79.0 ± 2.5 | 82.6 ± 1.9 | 40.8 ± 12.9 | 228 ± 25 |
| EPIC | 5% | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20.0 ± 0.0 | 0.0 ± 0.0 | 104 ± 29 |
| EPIC + SPARE | 5% | 3 | 23.8 ± 20.2 | 65.2 ± 8.9 | 71.5 ± 7.2 | 21.1 ± 25.0 | 103 ± 21 |
| Strat. random (equal) | 5% | 3 | 70.8 ± 1.7 | 88.7 ± 0.6 | 90.0 ± 0.3 | 70.9 ± 4.5 | 483 ± 0 |
| GC-FL (equal) [ours] | 5% | 3 | 58.8 ± 9.8 | 85.9 ± 2.6 | 87.7 ± 2.0 | 55.4 ± 9.2 | 483 ± 0 |
| Oracle GC-FL (true groups) | 5% | 3 | 57.9 ± 10.0 | 87.0 ± 0.8 | 88.7 ± 0.3 | 56.2 ± 7.3 | 483 ± 0 |
| Random + SPARE | 10% | 2 | 12.1 ± 14.6 | 44.9 ± 11.9 | 55.5 ± 9.2 | 10.6 ± 11.8 | 48 ± 12 |
| CRAIG + SPARE | 10% | 2 | 55.3 ± 6.1 | 83.7 ± 1.5 | 86.4 ± 1.4 | 49.6 ± 10.4 | 308 ± 13 |
| EPIC | 10% | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20.0 ± 0.0 | 0.0 ± 0.0 | 88 ± 13 |
| EPIC + SPARE | 10% | 2 | 18.3 ± 25.8 | 53.3 ± 7.0 | 62.5 ± 5.6 | 18.3 ± 25.8 | 88 ± 13 |
| Strat. random (equal) | 10% | 2 | 72.6 ± 7.7 | 88.0 ± 1.7 | 89.6 ± 0.8 | 71.7 ± 0.5 | 483 ± 0 |
| GC-FL (equal) [ours] | 10% | 2 | 56.4 ± 5.7 | 86.8 ± 0.6 | 88.3 ± 0.8 | 49.7 ± 8.7 | 483 ± 0 |
