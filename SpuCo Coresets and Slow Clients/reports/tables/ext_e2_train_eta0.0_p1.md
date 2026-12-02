Corr 0.95, label noise 0% (train only), equal-step protocol; SPARE power fixed to p = 1. Mass = share of the training sampling weight carried by noisy / true-minority examples.

| Method | Budget | Noise filter | seeds | WGA (%) | Avg acc. (%) | Noise mass (%) | Minority mass (%) | Noise removed (%) | Minority removed (%) |
|---|---|---|---|---|---|---|---|---|---|
| SPARE (full data) | 100% | no filter | 3 | 88.0 ± 1.6 | 95.6 ± 0.4 | 0.0 ± 0.0 | 78.5 ± 2.5 | – | 0.0 ± 0.0 |
| SPARE (full data) | 100% | trajectory GMM in minority clusters [ours] | 3 | 6.0 ± 8.8 | 67.6 ± 0.7 | 0.0 ± 0.0 | 76.4 ± 3.9 | – | 68.1 ± 6.2 |
| SPARE (full data) | 100% | trajectory persistence rule [ours] | 3 | 86.9 ± 1.8 | 94.3 ± 0.9 | 0.0 ± 0.0 | 78.7 ± 2.2 | – | 2.2 ± 0.2 |
| Strat. random | 5% | no filter | 3 | 89.6 ± 0.4 | 94.7 ± 0.3 | 0.0 ± 0.0 | 78.6 ± 2.4 | – | 0.0 ± 0.0 |
| Strat. random | 5% | trajectory GMM in minority clusters [ours] | 3 | 1.7 ± 1.7 | 65.5 ± 2.7 | 0.0 ± 0.0 | 76.5 ± 3.8 | – | 68.1 ± 6.2 |
| Strat. random | 5% | trajectory persistence rule [ours] | 3 | 87.6 ± 2.2 | 93.9 ± 1.0 | 0.0 ± 0.0 | 78.8 ± 2.0 | – | 2.2 ± 0.2 |
