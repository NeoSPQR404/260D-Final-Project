#!/bin/zsh
# usage: run_ext_jobs.sh <jobfile> <parallel> <script> ; waits for purity grid to finish first
cd "$(dirname $0)/.."
while pgrep -f ext_traj_purity >/dev/null; do sleep 60; done
i=0
cat $1 | while read line; do i=$((i+1)); echo "$i|$line"; done | \
  xargs -P $2 -I{} zsh -c 'n=${1%%|*}; a=${1#*|}; TORCH_THREADS=2 .venv/bin/python experiments/'$3' ${=a} > logs/'${1:t:r}'_$n.log 2>&1; echo done $n' _ {}
