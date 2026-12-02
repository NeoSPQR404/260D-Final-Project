Corr 0.95, label noise 5% (train only), equal-step protocol; SPARE's default silhouette-based power. Mass = share of the training sampling weight carried by noisy / true-minority examples.

| Method | Budget | Noise filter | seeds | WGA (%) | Avg acc. (%) | Noise mass (%) | Minority mass (%) | Noise removed (%) | Minority removed (%) |
|---|---|---|---|---|---|---|---|---|---|
| ERM (full data) | 100% | no filter | 3 | 70.9 ± 6.9 | 89.1 ± 1.2 | 5.0 ± 0.0 | 4.8 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| SPARE (full data) | 100% | no filter | 3 | 43.8 ± 38.1 | 73.9 ± 14.1 | 40.8 ± 0.1 | 39.2 ± 0.1 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| SPARE (full data) | 100% | oracle (true noise labels) | 3 | 81.9 ± 10.4 | 94.4 ± 1.6 | 0.0 ± 0.0 | 79.9 ± 0.1 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| SPARE (full data) | 100% | DivideMix-style GMM on ERM loss | 3 | 0.0 ± 0.0 | 20.0 ± 0.0 | 0.1 ± 0.0 | 0.0 ± 0.0 | 98.9 ± 0.1 | 100.0 ± 0.0 |
| SPARE (full data) | 100% | trajectory GMM in minority clusters [ours] | 3 | 44.5 ± 41.6 | 83.4 ± 12.4 | 7.0 ± 2.0 | 72.8 ± 2.2 | 91.2 ± 4.4 | 20.9 ± 19.7 |
| SPARE (full data) | 100% | trajectory persistence rule [ours] | 3 | 59.9 ± 36.4 | 87.1 ± 6.7 | 19.2 ± 2.0 | 60.8 ± 2.0 | 68.6 ± 4.4 | 2.0 ± 0.7 |
| EPIC + SPARE | 5% | no filter | 3 | 32.3 ± 28.0 | 69.8 ± 5.4 | 39.2 ± 0.8 | 39.4 ± 2.3 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Strat. random | 5% | no filter | 3 | 23.7 ± 20.9 | 69.0 ± 7.0 | 40.8 ± 1.3 | 39.1 ± 1.3 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Strat. random | 5% | oracle (true noise labels) | 3 | 84.5 ± 10.1 | 93.5 ± 2.3 | 0.0 ± 0.0 | 80.0 ± 0.1 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| Strat. random | 5% | DivideMix-style GMM on ERM loss | 3 | 0.0 ± 0.0 | 20.0 ± 0.0 | 0.1 ± 0.1 | 0.0 ± 0.0 | 98.9 ± 0.1 | 100.0 ± 0.0 |
| Strat. random | 5% | trajectory GMM in minority clusters [ours] | 3 | 36.3 ± 39.8 | 83.1 ± 9.8 | 6.9 ± 2.1 | 72.8 ± 2.3 | 91.2 ± 4.4 | 20.9 ± 19.7 |
| Strat. random | 5% | trajectory persistence rule [ours] | 3 | 56.3 ± 26.1 | 83.4 ± 4.7 | 19.5 ± 1.7 | 60.5 ± 1.6 | 68.6 ± 4.4 | 2.0 ± 0.7 |
| GC-FL | 5% | no filter | 3 | 26.1 ± 23.4 | 70.2 ± 7.0 | 39.9 ± 0.5 | 40.1 ± 0.6 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| GC-FL | 5% | oracle (true noise labels) | 3 | 82.8 ± 11.7 | 93.7 ± 1.8 | 0.0 ± 0.0 | 79.9 ± 0.1 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| GC-FL | 5% | DivideMix-style GMM on ERM loss | 3 | 0.0 ± 0.0 | 20.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 98.9 ± 0.1 | 100.0 ± 0.0 |
| GC-FL | 5% | trajectory GMM in minority clusters [ours] | 3 | 35.5 ± 37.4 | 82.2 ± 9.2 | 6.9 ± 1.9 | 72.8 ± 2.2 | 91.2 ± 4.4 | 20.9 ± 19.7 |
| GC-FL | 5% | trajectory persistence rule [ours] | 3 | 53.5 ± 26.9 | 83.0 ± 3.1 | 18.7 ± 2.0 | 61.2 ± 2.0 | 68.6 ± 4.4 | 2.0 ± 0.7 |
