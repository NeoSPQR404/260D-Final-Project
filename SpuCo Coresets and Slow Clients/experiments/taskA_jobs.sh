#!/bin/zsh
# Task A: commands that produce every row in results/central_refs.jsonl and results/taskA/*.jsonl.
# Reconstructed from the config fields stored in each result row (the original runs were launched by hand).
# All scripts skip (method, seed, ...) combinations already present in their output file, except
# taskA_diagnostics.py, which appends unconditionally -- run each diagnostics line once.
# Run from the repo root with the project venv; CPU, TORCH_THREADS=2 per process.
set -e
cd "$(dirname $0)/.."
PY=.venv/bin/python

# --- central references (results/central_refs.jsonl)
$PY experiments/central_refs.py --corr 0.95  --seeds 0 1 2 --warmup 2 --methods erm spare oracle_gb
$PY experiments/central_refs.py --corr 0.995 --seeds 0 1 2 --warmup 2 --methods erm spare oracle_gb
$PY experiments/central_refs.py --corr 0.99  --seeds 0 1 2 --warmup 1 --methods erm spare
$PY experiments/central_refs.py --corr 0.995 --seeds 0 1   --warmup 1 --methods spare
$PY experiments/central_refs.py --corr 0.95  --seeds 0 1 2 --warmup 1 --methods spare   # seed 2 added in the review fix

# --- selection diagnostics (results/taskA/{diagnostics,epic_filter,purity}.jsonl); all 16 methods, budgets 5-30%
$PY experiments/taskA_diagnostics.py --corr 0.95 --seeds 0 1 2 --warmup 2 --tag main
$PY experiments/taskA_diagnostics.py --corr 0.95 --seeds 0 --warmup 2 --feature grad+emb --tag feat_grademb
$PY experiments/taskA_diagnostics.py --corr 0.95 --seeds 0 --warmup 2 --feature emb --tag feat_emb
$PY experiments/taskA_diagnostics.py --corr 0.95 --seeds 0 1 2 --warmup 1 --tag warmup1   # seeds 1-2 added in the review fix
$PY experiments/taskA_diagnostics.py --corr 0.95 --seeds 0 1 2 --warmup 5 --tag warmup5   # seeds 1-2 added in the review fix
for w in 1 2 3 5; do   # purity vs warm-up at corr 0.99 (one cheap method; the purity row is what is used)
  $PY experiments/taskA_diagnostics.py --corr 0.99 --seeds 0 1 --warmup $w --budgets 0.05 --methods random --tag c99_warmup$w
done
$PY experiments/taskA_diagnostics.py --corr 0.95 --seeds 0 1 --warmup 5 --budgets 0.02 --methods random --tag c95_warmup5

# --- training on subsets (results/taskA/train.jsonl), equal-step protocol
M="random+spare craig+spare epic epic+spare strat_random_equal gcfl_equal"
$PY experiments/taskA_train.py --corr 0.99 --seeds 0 1 2 --budgets 0.05 --warmup 1 --methods random+spare craig+spare epic+spare strat_random_equal gcfl_equal oracle_gcfl
$PY experiments/taskA_train.py --corr 0.99 --seeds 0 1   --budgets 0.05 0.1 --warmup 1 --methods ${=M}
$PY experiments/taskA_train.py --corr 0.95 --seeds 0 1 2 --budgets 0.02 --warmup 1 --methods random+spare craig+spare strat_random_equal gcfl_equal oracle_gcfl
$PY experiments/taskA_train.py --corr 0.95 --seeds 0 1 2 --budgets 0.05 --warmup 1 --methods random+spare craig+spare strat_random_equal gcfl_equal   # seed 2 added in the review fix
$PY experiments/taskA_train.py --corr 0.95 --seeds 0 1   --budgets 0.02 --warmup 5 --methods strat_random_equal gcfl_equal   # impure-cluster ablation
