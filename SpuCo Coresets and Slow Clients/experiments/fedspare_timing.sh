#!/bin/zsh
# Group-inference quality of federated SPARE vs the time it is run (snapshot vs trajectory features).
# Inference only: the run stops shortly after SPARE (horizon = spare_time + 0.5), so WGA in these rows is meaningless;
# only spare_info (purity, minority_recall, k, silhouette) is used.
cd "$(dirname $0)/.."
for s in 0 1 2; do for st in 1 2 3 5 8 12 20; do for f in snapshot trajectory; do
  h=$(( st + 0.5 ))
  OMP_NUM_THREADS=1 TORCH_THREADS=1 .venv/bin/python experiments/taskB_run.py --name "inference $f t=$st" \
    --spare_features $f --spare_time $st --horizon $h --eval_every $h --server cache --seed $s --out fedspare_timing
done; done; done
