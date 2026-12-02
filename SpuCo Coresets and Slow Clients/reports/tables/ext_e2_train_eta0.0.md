Corr 0.95, label noise 0% (train only), equal-step protocol; SPARE's default silhouette-based power. Mass = share of the training sampling weight carried by noisy / true-minority examples.

| Method | Budget | Noise filter | seeds | WGA (%) | Avg acc. (%) | Noise mass (%) | Minority mass (%) | Noise removed (%) | Minority removed (%) |
|---|---|---|---|---|---|---|---|---|---|
| SPARE (full data) | 100% | no filter | 3 | 77.8 ± 18.9 | 94.3 ± 2.7 | 0.0 ± 0.0 | 79.4 ± 0.9 | – | 0.0 ± 0.0 |
| SPARE (full data) | 100% | trajectory GMM in minority clusters [ours] | 3 | 6.0 ± 8.8 | 64.5 ± 4.9 | 0.0 ± 0.0 | 78.3 ± 0.8 | – | 68.1 ± 6.2 |
| SPARE (full data) | 100% | trajectory persistence rule [ours] | 3 | 75.3 ± 20.0 | 92.5 ± 2.2 | 0.0 ± 0.0 | 79.4 ± 0.9 | – | 2.2 ± 0.2 |
| Strat. random | 5% | no filter | 3 | 77.5 ± 20.8 | 93.3 ± 2.6 | 0.0 ± 0.0 | 79.5 ± 0.8 | – | 0.0 ± 0.0 |
| Strat. random | 5% | trajectory GMM in minority clusters [ours] | 3 | 1.7 ± 1.7 | 62.8 ± 5.0 | 0.0 ± 0.0 | 78.3 ± 0.8 | – | 68.1 ± 6.2 |
| Strat. random | 5% | trajectory persistence rule [ours] | 3 | 78.8 ± 16.7 | 92.8 ± 2.0 | 0.0 ± 0.0 | 79.5 ± 0.8 | – | 2.2 ± 0.2 |
