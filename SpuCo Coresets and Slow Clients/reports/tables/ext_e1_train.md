Corr 0.95, 2% budget, equal-step protocol (SGD steps of 20 full-data epochs), test metrics at the best-validation-WGA checkpoint.

| Group inference | Method | seeds | WGA (%) | Avg acc. (%) | # minority kept |
|---|---|---|---|---|---|
| LeNet snapshot @1 ep (tuned warm-up) | Strat. random | 3 | 70.1 ± 14.9 | 89.0 ± 3.2 | 752 ± 26 |
| LeNet snapshot @1 ep (tuned warm-up) | GC-FL | 3 | 71.1 ± 21.8 | 89.1 ± 3.2 | 748 ± 29 |
| LeNet snapshot @5 ep | Strat. random | 3 | 36.6 ± 16.9 | 76.3 ± 7.1 | 397 ± 88 |
| LeNet snapshot @5 ep | GC-FL | 3 | 60.6 ± 1.8 | 84.0 ± 1.9 | 548 ± 27 |
| LeNet trajectory 0–5 ep [ours] | Strat. random | 3 | 49.5 ± 41.4 | 82.9 ± 12.5 | 735 ± 28 |
| LeNet trajectory 0–5 ep [ours] | GC-FL | 3 | 48.1 ± 32.9 | 83.9 ± 8.4 | 718 ± 34 |
| TinyNet snapshot @1 ep | Strat. random | 3 | 51.5 ± 36.7 | 83.2 ± 11.1 | 714 ± 27 |
| TinyNet snapshot @1 ep | GC-FL | 3 | 48.8 ± 35.4 | 83.1 ± 7.7 | 699 ± 20 |
| TinyNet trajectory 0–5 ep [ours] | Strat. random | 3 | 14.0 ± 24.2 | 56.9 ± 17.6 | 643 ± 20 |
| TinyNet trajectory 0–5 ep [ours] | GC-FL | 3 | 8.1 ± 14.0 | 55.0 ± 14.4 | 627 ± 17 |
| LeNet snapshot @1 ep, p=1 | Strat. random | 3 | 79.0 ± 5.0 | 90.9 ± 0.7 | 752 ± 26 |
| LeNet snapshot @1 ep, p=1 | GC-FL | 3 | 83.9 ± 0.5 | 91.0 ± 0.5 | 748 ± 29 |
| LeNet snapshot @5 ep, p=1 | Strat. random | 3 | 36.6 ± 16.9 | 76.3 ± 7.1 | 397 ± 88 |
| LeNet snapshot @5 ep, p=1 | GC-FL | 3 | 60.6 ± 1.8 | 84.0 ± 1.9 | 548 ± 27 |
| LeNet trajectory 0–5 ep, p=1 [ours] | Strat. random | 3 | 80.8 ± 3.7 | 90.9 ± 0.4 | 735 ± 28 |
| LeNet trajectory 0–5 ep, p=1 [ours] | GC-FL | 3 | 79.8 ± 1.2 | 90.3 ± 0.6 | 718 ± 34 |
| TinyNet trajectory 0–5 ep, p=1 [ours] | Strat. random | 3 | 75.0 ± 2.5 | 89.5 ± 0.6 | 643 ± 20 |
| TinyNet trajectory 0–5 ep, p=1 [ours] | GC-FL | 3 | 72.7 ± 5.6 | 88.9 ± 1.0 | 627 ± 17 |
