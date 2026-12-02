#!/bin/zsh
cd "$(dirname $0)/.."
while pgrep -f "run_ext_jobs.sh experiments/ext_train_jobs.txt" >/dev/null; do sleep 60; done
experiments/run_ext_jobs.sh experiments/ext_train_jobs2.txt 4 ext_train.py
