#!/bin/bash
# One batch: two single-thread workers share the queue; each stops starting new jobs after $1 minutes.
cd "$(dirname "$0")"
rm -rf claims progress; mkdir -p logs
python3 run_queue.py 0 --max-minutes ${1:-80} >> logs/w0.out 2>&1 &
python3 run_queue.py 1 --max-minutes ${1:-80} >> logs/w1.out 2>&1 &
wait
echo "BATCH DONE $(date '+%H:%M') results: $(ls results/*.json 2>/dev/null | wc -l) failed: $(ls results/*.err 2>/dev/null | wc -l)"
