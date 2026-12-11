#!/bin/zsh
# usage: run_final_jobs.sh <jobfile> <parallel> <script>   (one job per line; logs/<jobfile>_<n>.log)
cd "$(dirname $0)/.."
i=0
cat $1 | while read line; do i=$((i+1)); echo "$i|$line"; done | \
  xargs -P $2 -I{} zsh -c 'n=${1%%|*}; a=${1#*|}; OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TORCH_THREADS=2 .venv/bin/python experiments/'$3' ${=a} > logs/'${1:t:r}'_$n.log 2>&1; echo done $n $?' _ {}
