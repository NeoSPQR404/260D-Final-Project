Test WGA (%) after global unstructured pruning of an ERM-trained LeNet (corr 0.95; dense WGA 67.9 ± 10.0), then fine-tuning with the mask fixed for one full-data epoch of SGD steps (best-validation-WGA checkpoint); 3 seed(s).

| Sparsity | Score | no fine-tuning | full data | full data + SPARE | random 5% | group-balanced 5% [ours] |
|---|---|---|---|---|---|---|
| 80% | magnitude | 72.9 ± 6.6 | 76.0 ± 4.1 | 84.9 ± 6.1 | 71.1 ± 4.8 | 84.6 ± 4.5 |
| 80% | SNIP, random batch | 40.9 ± 18.2 | 68.0 ± 3.0 | 75.6 ± 16.1 | 62.6 ± 9.2 | 77.3 ± 18.3 |
| 80% | SNIP, group-balanced batch [ours] | 56.8 ± 10.5 | 73.6 ± 6.4 | 80.8 ± 15.4 | 65.7 ± 1.6 | 80.3 ± 14.1 |
| 90% | magnitude | 65.2 ± 16.2 | 72.3 ± 2.5 | 81.8 ± 10.6 | 62.2 ± 5.3 | 80.4 ± 12.0 |
| 90% | SNIP, random batch | 14.6 ± 25.3 | 65.6 ± 9.4 | 65.9 ± 39.5 | 48.2 ± 10.0 | 65.0 ± 39.4 |
| 90% | SNIP, group-balanced batch [ours] | 2.6 ± 2.0 | 60.2 ± 4.0 | 68.7 ± 29.7 | 41.8 ± 4.6 | 69.5 ± 32.0 |
| 95% | magnitude | 48.5 ± 12.5 | 61.0 ± 11.7 | 69.2 ± 29.1 | 37.7 ± 13.1 | 69.1 ± 33.8 |
| 95% | SNIP, random batch | 0.2 ± 0.3 | 45.0 ± 4.7 | 57.3 ± 49.6 | 34.5 ± 16.4 | 57.0 ± 49.4 |
| 95% | SNIP, group-balanced batch [ours] | 2.3 ± 3.7 | 47.1 ± 16.1 | 58.0 ± 50.3 | 27.1 ± 19.9 | 57.5 ± 49.9 |
