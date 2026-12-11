#!/bin/zsh
# Same as fedspare_timing.sh but with the MAJORITY-only clients slow (placement fast): the minority clients report
# every round, so the server model learns the minority sooner and late snapshots may lose the groups.
cd "$(dirname $0)/.."
while pgrep -f fedspare_timing.sh >/dev/null; do sleep 20; done
for s in 0 1 2; do for st in 2 3 5 8 12 20; do for f in snapshot trajectory; do
  h=$(( st + 0.5 ))
  OMP_NUM_THREADS=1 TORCH_THREADS=1 .venv/bin/python experiments/taskB_run.py --name "inference fast-slow $f t=$st" \
    --placement fast --spare_features $f --spare_time $st --horizon $h --eval_every $h --server cache --seed $s --out fedspare_timing
done; done; done
