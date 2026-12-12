#!/bin/bash
# spuco-library reference runs, 1 thread: SPARE (lr 1e-3) 3 seeds x 30 epochs, then ERM 3 seeds x 20 epochs
cd "$(dirname "$0")"
for s in 0 1 2; do
  python3 ref_central.py spare $s 30 ../data results/ref_spare_s$s.json 1 1e-3 2>&1 | grep --line-buffered -E "^epoch|^\{|Error|Traceback" > results/ref_spare_s$s.log
done
for s in 0 1 2; do
  python3 ref_central.py erm $s 20 ../data results/ref_erm_s$s.json 1 2>&1 | grep --line-buffered -E "^epoch|^\{|Error|Traceback" > results/ref_erm_s$s.log
done
echo ALLDONE > results/ref_done.flag
