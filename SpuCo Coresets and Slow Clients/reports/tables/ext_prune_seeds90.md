Test WGA (%) per seed at 90% sparsity.

| Base | Score | Fine-tuning | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|
| ERM | magnitude | no fine-tuning | 47.9 | 79.8 | 67.8 |
| ERM | magnitude | full data | 75.1 | 70.3 | 71.3 |
| ERM | magnitude | full data + SPARE | 88.9 | 86.9 | 69.6 |
| ERM | magnitude | random 5% | 57.4 | 67.9 | 61.3 |
| ERM | magnitude | group-balanced 5% [ours] | 85.4 | 89.2 | 66.7 |
| ERM | SNIP, random batch | no fine-tuning | 0.0 | 43.7 | 0.0 |
| ERM | SNIP, random batch | full data | 54.9 | 72.5 | 69.3 |
| ERM | SNIP, random batch | full data + SPARE | 88.4 | 89.0 | 20.3 |
| ERM | SNIP, random batch | random 5% | 37.7 | 57.6 | 49.3 |
| ERM | SNIP, random batch | group-balanced 5% [ours] | 84.1 | 91.2 | 19.6 |
| ERM | SNIP, group-balanced batch [ours] | no fine-tuning | 2.4 | 0.8 | 4.8 |
| ERM | SNIP, group-balanced batch [ours] | full data | 57.2 | 58.7 | 64.7 |
| ERM | SNIP, group-balanced batch [ours] | full data + SPARE | 81.8 | 89.7 | 34.7 |
| ERM | SNIP, group-balanced batch [ours] | random 5% | 37.5 | 46.6 | 41.4 |
| ERM | SNIP, group-balanced batch [ours] | group-balanced 5% [ours] | 85.1 | 90.7 | 32.8 |
| SPARE | magnitude | no fine-tuning | 79.3 | 71.6 | 18.8 |
| SPARE | magnitude | full data | 77.8 | 78.3 | 67.1 |
| SPARE | magnitude | full data + SPARE | 87.4 | 87.7 | 18.8 |
| SPARE | magnitude | random 5% | 77.3 | 80.4 | 67.1 |
| SPARE | magnitude | group-balanced 5% [ours] | 88.2 | 91.7 | 19.1 |
| SPARE | SNIP, random batch | no fine-tuning | 2.2 | 0.0 | 33.0 |
| SPARE | SNIP, random batch | full data | 49.7 | 77.5 | 54.0 |
| SPARE | SNIP, random batch | full data + SPARE | 86.1 | 89.2 | 30.3 |
| SPARE | SNIP, random batch | random 5% | 50.3 | 63.7 | 58.4 |
| SPARE | SNIP, random batch | group-balanced 5% [ours] | 83.7 | 92.4 | 31.5 |
| SPARE | SNIP, group-balanced batch [ours] | no fine-tuning | 49.7 | 8.0 | 34.0 |
| SPARE | SNIP, group-balanced batch [ours] | full data | 65.5 | 64.0 | 74.9 |
| SPARE | SNIP, group-balanced batch [ours] | full data + SPARE | 83.2 | 88.5 | 31.8 |
| SPARE | SNIP, group-balanced batch [ours] | random 5% | 58.3 | 55.7 | 61.5 |
| SPARE | SNIP, group-balanced batch [ours] | group-balanced 5% [ours] | 88.9 | 91.9 | 35.9 |
