Our reimplementation (simulator v2, teammate protocol); corr 0.95; 10 clients; all minority data on clients 0–1; slow clients 5× slower; time unit = one fast local epoch; horizon 100; WGA / minority acc. at the best-validation-WGA checkpoint (ties go to the latest checkpoint); final and mean-over-t ≥ 55 test WGA use no model selection; first time test WGA ≥ 80 is given per seed (– = never).

| Training | Slow clients | seeds | WGA (%) | Minority acc. (%) | ρ_eff (raw) | ρ_eff (weighted) | u_k slow / fast | Final test WGA (%) | Mean test WGA, t ≥ 55 (%) | First t with test WGA ≥ 80 | Selection time, total over slow clients (units) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Async + fed. SPARE | majority | 2 | 90.4 ± 1.4 | 95.6 ± 0.2 | 0.941 | 0.941 | 19 / 97 | 90.4 ± 1.4 | 87.9 ± 0.6 | 20 / 20 | 0.0 |
| Async + fed. SPARE | minority | 2 | 1.4 ± 0.2 | 47.8 ± 1.5 | 0.988 | 0.988 | 19 / 97 | 1.4 ± 0.2 | 0.4 ± 0.2 | – / – | 0.0 |
| +1/rate scaling | minority | 2 | 63.0 ± 4.6 | 88.2 ± 1.1 | 0.988 | 0.988 | 19 / 97 | 45.8 ± 28.9 | 45.8 ± 15.0 | – / – | 0.0 |
| +group-weighted cache | minority | 2 | 85.7 ± 4.8 | 94.4 ± 0.3 | 0.988 | 0.988 | 19 / 97 | 81.1 ± 3.2 | 65.6 ± 1.0 | 65 / 65 | 0.0 |
| +random subset (slow) | minority | 2 | 83.9 ± 4.0 | 93.4 ± 0.5 | 0.952 | 0.952 | 93 / 97 | 33.7 ± 38.6 | 68.0 ± 11.7 | 75 / 70 | 0.0 |
| +EPIC subset (slow) | minority | 2 | 61.7 ± 7.3 | 83.3 ± 1.6 | 0.965 | 0.974 | 62 / 97 | 53.9 ± 18.3 | 24.0 ± 10.4 | – / – | 62.0 |
| +GC-FL coreset (slow) | minority | 2 | 79.6 ± 0.1 | 92.3 ± 0.3 | 0.963 | 0.963 | 67 / 97 | 72.7 ± 10.4 | 56.0 ± 9.1 | 75 / 100 | 51.7 |
| +strat. random (slow) | minority | 2 | 85.9 ± 4.3 | 94.5 ± 0.8 | 0.952 | 0.952 | 93 / 97 | 41.6 ± 58.8 | 64.4 ± 13.9 | 60 / 55 | 0.1 |
| +fewer local steps (slow) | minority | 2 | 85.2 ± 4.0 | 93.7 ± 0.7 | 0.952 | 0.952 | 93 / 97 | 83.1 ± 4.2 | 67.2 ± 7.6 | 75 / 75 | 0.0 |
| +GC-FL coreset (slow), scaled | minority | 2 | 42.8 ± 60.5 | 57.0 ± 51.8 | 0.962 | 0.962 | 68 / 97 | 0.0 ± 0.0 | 7.8 ± 11.1 | 60 / – | 50.6 |
| +strat. random (slow), scaled | minority | 2 | 87.1 ± 0.5 | 93.7 ± 0.9 | 0.952 | 0.952 | 93 / 97 | 0.0 ± 0.0 | 32.3 ± 12.5 | 50 / 70 | 0.1 |
| +fewer local steps (slow), scaled | minority | 2 | 89.5 ± 0.5 | 95.5 ± 0.1 | 0.952 | 0.952 | 93 / 97 | 44.1 ± 62.3 | 76.3 ± 1.3 | 40 / 35 | 0.0 |
| +GC-FL coreset + cache | minority | 2 | 85.4 ± 1.1 | 93.4 ± 0.5 | 0.963 | 0.963 | 67 / 97 | 74.5 ± 14.9 | 56.2 ± 7.6 | 90 / 85 | 52.2 |
| +strat. random + cache | minority | 2 | 81.7 ± 0.2 | 92.6 ± 0.7 | 0.952 | 0.952 | 93 / 97 | 66.6 ± 30.2 | 57.1 ± 22.3 | 70 / 60 | 0.1 |
