#!/bin/zsh
# after batch 2: noise-filter diagnostics + revised filter (batch 3), then the async-FL runs
cd "$(dirname $0)/.."
while pgrep -f "run_final_queue.sh" >/dev/null; do sleep 30; done
(cd experiments && OMP_NUM_THREADS=2 TORCH_THREADS=2 ../.venv/bin/python ext_filter_diag.py > ../logs/filter_diag.log 2>&1) &
experiments/run_final_jobs.sh experiments/final_jobs3.txt 4 ext_train.py
wait
OMP_NUM_THREADS=2 TORCH_THREADS=2 .venv/bin/python experiments/run_jobs.py experiments/taskB_final_jobs.txt 5 taskB_final
