#!/bin/zsh
# Runs the final-report job lists one after another (each list: N jobs in parallel).
cd "$(dirname $0)/.."
while pgrep -f "final_jobs1.txt" >/dev/null; do sleep 30; done
experiments/run_final_jobs.sh experiments/final_jobs2_central.txt 2 central_refs.py
experiments/run_final_jobs.sh experiments/final_jobs2.txt 5 taskA_train.py
