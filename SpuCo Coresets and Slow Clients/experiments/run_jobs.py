"""Run lines of a job file (each = args to experiments/taskB_run.py) with a process pool.
usage: python experiments/run_jobs.py <jobfile> <parallelism> <logprefix>"""
import os
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
jobs = [l.strip() for l in open(sys.argv[1]) if l.strip() and not l.startswith("#")]


def run(i_line):
    i, line = i_line
    with open(f"{ROOT}/logs/{sys.argv[3]}_{i}.log", "w") as fh:
        subprocess.run([sys.executable, f"{ROOT}/experiments/taskB_run.py", *shlex.split(line)],
                       stdout=fh, stderr=subprocess.STDOUT, cwd=ROOT)
    print("done", i, line, flush=True)


with ThreadPoolExecutor(int(sys.argv[2])) as ex:
    list(ex.map(run, enumerate(jobs, 1)))
