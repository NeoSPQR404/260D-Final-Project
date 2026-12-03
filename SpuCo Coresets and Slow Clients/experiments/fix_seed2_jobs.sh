#!/bin/zsh
# Review fix C3: missing seed-2 / multi-seed runs for Task A (corr 0.95, 1-epoch warm-up) and purity diagnostics.
cd "$(dirname $0)/.."
export TORCH_THREADS=2
.venv/bin/python experiments/central_refs.py --corr 0.95 --seeds 2 --warmup 1 --methods spare > logs/fix_central_s2.log 2>&1 &
.venv/bin/python experiments/taskA_train.py --corr 0.95 --seeds 2 --budgets 0.05 --warmup 1 \
  --methods random+spare craig+spare strat_random_equal gcfl_equal > logs/fix_taskA_c95_5pct_s2.log 2>&1 &
.venv/bin/python experiments/taskA_diagnostics.py --corr 0.95 --seeds 1 2 --warmup 1 --tag warmup1 > logs/fix_diag_w1.log 2>&1 &
.venv/bin/python experiments/taskA_diagnostics.py --corr 0.95 --seeds 1 2 --warmup 5 --tag warmup5 > logs/fix_diag_w5.log 2>&1 &
wait
