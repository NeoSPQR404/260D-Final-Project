Corr 0.95, label noise 5% (train only), equal-step protocol; SPARE power fixed to p = 1. Mass = share of the training sampling weight carried by noisy / true-minority examples.

| Method | Budget | Noise filter | seeds | WGA (%) | Avg acc. (%) | Noise mass (%) | Minority mass (%) | Noise removed (%) | Minority removed (%) |
|---|---|---|---|---|---|---|---|---|---|
| SPARE (full data) | 100% | no filter | 3 | 67.7 ± 4.3 | 82.3 ± 0.7 | 40.8 ± 0.1 | 39.2 ± 0.1 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| SPARE (full data) | 100% | oracle (true noise labels) | 3 | 83.9 ± 6.9 | 95.4 ± 0.8 | 0.0 ± 0.0 | 79.9 ± 0.1 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| SPARE (full data) | 100% | trajectory GMM in minority clusters [ours] | 3 | 47.9 ± 36.3 | 86.4 ± 7.3 | 6.8 ± 2.3 | 72.3 ± 1.5 | 91.2 ± 4.4 | 20.9 ± 19.7 |
| SPARE (full data) | 100% | trajectory persistence rule [ours] | 3 | 78.7 ± 3.8 | 90.7 ± 0.7 | 19.0 ± 2.2 | 60.9 ± 2.1 | 68.6 ± 4.4 | 2.0 ± 0.7 |
| Strat. random | 5% | no filter | 3 | 35.7 ± 3.8 | 72.8 ± 0.8 | 40.8 ± 1.3 | 39.2 ± 1.3 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Strat. random | 5% | oracle (true noise labels) | 3 | 90.2 ± 1.2 | 94.7 ± 0.7 | 0.0 ± 0.0 | 79.9 ± 0.1 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| Strat. random | 5% | trajectory GMM in minority clusters [ours] | 3 | 36.9 ± 39.1 | 84.3 ± 7.8 | 6.8 ± 2.4 | 72.4 ± 1.5 | 91.2 ± 4.4 | 20.9 ± 19.7 |
| Strat. random | 5% | trajectory persistence rule [ours] | 3 | 72.0 ± 1.1 | 87.0 ± 1.9 | 19.3 ± 1.9 | 60.7 ± 1.8 | 68.6 ± 4.4 | 2.0 ± 0.7 |
