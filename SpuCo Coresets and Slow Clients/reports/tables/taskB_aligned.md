Our reimplementation (simulator v2, teammate protocol); corr 0.95; 10 clients; all minority data on clients 0–1; slow clients 5× slower; time unit = one fast local epoch; horizon 100; test metrics at the best-validation-WGA checkpoint (ties go to the latest checkpoint).

| Training | Slow clients | seeds | WGA (%) | Minority acc. (%) | ρ_eff (raw) | ρ_eff (weighted) | u_k slow / fast | Test WGA at t=50 (%) | Time to best val WGA | Selection time (units) |
|---|---|---|---|---|---|---|---|---|---|---|
| Async + fed. SPARE | majority | 2 | 90.4 ± 1.4 | 95.6 ± 0.2 | 0.941 | 0.941 | 19 / 97 | 88.4 ± 2.5 | 100 ± 0 | 0.0 |
| Async + fed. SPARE | minority | 2 | 1.4 ± 0.2 | 47.8 ± 1.5 | 0.988 | 0.988 | 19 / 97 | 0.0 ± 0.0 | 100 ± 0 | 0.0 |
| +1/rate scaling | minority | 2 | 63.0 ± 4.6 | 88.2 ± 1.1 | 0.988 | 0.988 | 19 / 97 | 38.9 ± 1.3 | 82 ± 25 | 0.0 |
| +group-weighted cache | minority | 2 | 85.7 ± 4.8 | 94.4 ± 0.3 | 0.988 | 0.988 | 19 / 97 | 60.1 ± 0.4 | 72 ± 11 | 0.0 |
| +random subset (slow) | minority | 2 | 83.9 ± 4.0 | 93.4 ± 0.5 | 0.952 | 0.952 | 93 / 97 | 31.7 ± 44.9 | 88 ± 11 | 0.0 |
| +EPIC subset (slow) | minority | 2 | 61.7 ± 7.3 | 83.3 ± 1.6 | 0.965 | 0.974 | 62 / 97 | 0.0 ± 0.0 | 90 ± 14 | 62.0 |
| +GC-FL coreset (slow) | minority | 2 | 79.6 ± 0.1 | 92.3 ± 0.3 | 0.963 | 0.963 | 67 / 97 | 0.0 ± 0.0 | 95 ± 0 | 51.7 |
| +strat. random (slow) | minority | 2 | 85.9 ± 4.3 | 94.5 ± 0.8 | 0.952 | 0.952 | 93 / 97 | 36.0 ± 50.9 | 90 ± 7 | 0.1 |
| +fewer local steps (slow) | minority | 2 | 85.2 ± 4.0 | 93.7 ± 0.7 | 0.952 | 0.952 | 93 / 97 | 54.6 ± 16.3 | 85 ± 0 | 0.0 |
| +GC-FL coreset (slow), scaled | minority | 2 | 42.8 ± 60.5 | 57.0 ± 51.8 | 0.962 | 0.962 | 68 / 97 | 1.9 ± 2.6 | 80 ± 28 | 50.6 |
| +strat. random (slow), scaled | minority | 2 | 87.1 ± 0.5 | 93.7 ± 0.9 | 0.952 | 0.952 | 93 / 97 | 43.9 ± 62.0 | 78 ± 4 | 0.1 |
| +fewer local steps (slow), scaled | minority | 2 | 89.5 ± 0.5 | 95.5 ± 0.1 | 0.952 | 0.952 | 93 / 97 | 72.0 ± 5.0 | 75 ± 14 | 0.0 |
| +GC-FL coreset + cache | minority | 2 | 85.4 ± 1.1 | 93.4 ± 0.5 | 0.963 | 0.963 | 67 / 97 | 53.4 ± 6.6 | 92 ± 4 | 52.2 |
| +strat. random + cache | minority | 2 | 81.7 ± 0.2 | 92.6 ± 0.7 | 0.952 | 0.952 | 93 / 97 | 21.6 ± 30.6 | 88 ± 4 | 0.1 |
