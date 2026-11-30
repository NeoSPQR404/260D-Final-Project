| Training (simulator v1, corr 0.99, horizon 25) | seeds | WGA (%) | ρ_eff (raw) | ρ_eff (weighted) | u_k slow |
|---|---|---|---|---|---|
| async+fedSPARE, slow=minority | 2 | 0.0 ± 0.0 | 0.9978 | 0.9978 | [(4, 4)] |
| async+fedSPARE, slow=majority | 2 | 16.0 ± 22.7 | 0.9884 | 0.9884 | [(4, 4)] |
| +random subset (slow) | 2 | 0.0 ± 0.0 | 0.9927 | 0.9927 | [(15, 15)] |
| +GC-FL coreset (slow) | 2 | 0.0 ± 0.0 | 0.9927 | 0.9927 | [(15, 15)] |
| +EPIC subset (slow) | 2 | 0.0 ± 0.0 | 0.9933 | 0.9959 | [(13, 13), (14, 14)] |
| +EPIC subset (slow), scaled | 2 | 0.0 ± 0.0 | 0.9935 | 0.9959 | [(13, 13)] |
| +random subset (slow), scaled | 2 | 0.0 ± 0.0 | 0.9927 | 0.9927 | [(15, 15)] |
| +GC-FL coreset (slow), scaled | 2 | 0.0 ± 0.0 | 0.9927 | 0.9927 | [(15, 15)] |
| +fewer local steps (slow) | 2 | 0.0 ± 0.0 | 0.9903 | 0.9903 | [(21, 21)] |
| +CRAIG coreset (slow) | 2 | 0.0 ± 0.0 | 0.9927 | 0.9927 | [(15, 15)] |
| +fewer local steps (slow), scaled | 2 | 0.0 ± 0.0 | 0.9903 | 0.9903 | [(21, 21)] |
