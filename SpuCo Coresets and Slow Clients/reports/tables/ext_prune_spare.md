Test WGA (%) after global unstructured pruning of a SPARE-trained LeNet (corr 0.95; dense WGA 72.9 ± 25.3), then fine-tuning with the mask fixed for one full-data epoch of SGD steps (best-validation-WGA checkpoint); 3 seed(s).

| Sparsity | Score | no fine-tuning | full data | full data + SPARE | random 5% | group-balanced 5% [ours] |
|---|---|---|---|---|---|---|
| 80% | magnitude | 67.4 ± 26.4 | 74.4 ± 2.8 | 68.7 ± 32.9 | 75.3 ± 8.7 | 70.9 ± 31.2 |
| 80% | SNIP, random batch | 44.2 ± 12.6 | 73.3 ± 3.3 | 70.6 ± 33.7 | 68.7 ± 4.5 | 74.5 ± 28.5 |
| 80% | SNIP, group-balanced batch [ours] | 54.1 ± 19.5 | 71.2 ± 2.3 | 69.0 ± 32.9 | 73.4 ± 3.0 | 73.2 ± 26.7 |
| 90% | magnitude | 56.6 ± 32.9 | 74.4 ± 6.3 | 64.6 ± 39.7 | 74.9 ± 6.9 | 66.3 ± 40.9 |
| 90% | SNIP, random batch | 11.7 ± 18.4 | 60.4 ± 15.0 | 68.5 ± 33.1 | 57.5 ± 6.8 | 69.2 ± 32.9 |
| 90% | SNIP, group-balanced batch [ours] | 30.6 ± 21.1 | 68.1 ± 5.9 | 67.8 ± 31.3 | 58.5 ± 2.9 | 72.3 ± 31.5 |
| 95% | magnitude | 32.9 ± 29.2 | 59.7 ± 8.8 | 57.9 ± 50.3 | 66.2 ± 8.9 | 60.6 ± 52.5 |
| 95% | SNIP, random batch | 1.3 ± 2.3 | 47.7 ± 12.2 | 65.1 ± 44.3 | 41.4 ± 13.6 | 59.4 ± 51.5 |
| 95% | SNIP, group-balanced batch [ours] | 2.3 ± 4.0 | 43.5 ± 6.7 | 63.4 ± 42.6 | 36.6 ± 7.4 | 60.3 ± 42.4 |
