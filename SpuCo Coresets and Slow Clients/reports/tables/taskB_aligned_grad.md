Gradient alignment on slow clients, averaged over their rounds. The full gradient is the SPARE-weighted loss over all local data at the downloaded model.

| Slow-client policy | seeds | cos(sample grad, full grad) | ‖sample grad − full grad‖/‖full grad‖ | cos(update dir, full grad) | ‖unit update − unit full grad‖ |
|---|---|---|---|---|---|
| +GC-FL coreset (slow) | 1 | 0.962 | 0.250 | 0.341 | 1.136 |
| +EPIC subset (slow) | 1 | 0.729 | 0.672 | 0.308 | 1.158 |
| +fewer local steps (slow) | 1 | 0.952 | 0.291 | 0.342 | 1.136 |
| +random subset (slow) | 1 | 0.746 | 0.652 | 0.244 | 1.216 |
| +strat. random (slow) | 1 | 0.934 | 0.334 | 0.342 | 1.137 |
