"""Render the reports from templates in reports/src/, filling every number from the results files.

Placeholders (all computed here, never typed by hand):
  {{table:NAME}}                          -> reports/tables/NAME.md (built by make_tables.py)
  {{diag:METHOD:BUDGET:COL[:pm]}}         -> Task A diagnostics (corr 0.95, tag main), mean x100
  {{epicf:FRAC:COL[:pm]}}                 -> EPIC filter, mean x100
  {{craigord:BUDGET:COL}}                 -> CRAIG greedy-order stats (raw)
  {{purity:TAG:COL}}                      -> cluster purity, mean x100
  {{trainA:CORR:METHOD:BUDGET:COL[:mean]}}-> Task A training, mean ± std (or mean)
  {{ref:CORR:METHOD:COL[:mean]}}          -> central references (SPARE rows use warm-up 1)
  {{B:NAME:COL[:mean|:x100|:3]}}          -> Task B aligned results
  {{Bu:NAME:slow|fast}}                   -> mean updates per slow / fast client
  {{nB:NAME}} / {{nA:CORR:METHOD:BUDGET}} -> seed counts
Usage: python analysis/build_reports.py   (then pandoc -> PDF)
"""
import json
import os
import re
import subprocess

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def jl(path):
    path = f"{ROOT}/{path}"
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path) as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


D = jl("results/taskA/diagnostics.jsonl")
D = D[D.tag == "main"].drop_duplicates(["seed", "method", "budget"], keep="last")
E = jl("results/taskA/epic_filter.jsonl")
E = E[E.tag == "main"]
P = jl("results/taskA/purity.jsonl")
A = jl("results/taskA/train.jsonl")
A = A[(A.protocol == "equal_step") & (A.warmup == 1)]  # main setting; 5-epoch warm-up rows are an ablation
R = jl("results/central_refs.jsonl")
B = jl("results/taskB/aligned.jsonl")


def fmt(x, mode="pm", scale=1.0, nd=1):
    x = np.asarray([v for v in x if v is not None and v == v], float) * scale
    if len(x) == 0:
        raise ValueError("no data")
    if mode == "mean" or len(x) == 1:
        return f"{x.mean():.{nd}f}"
    return f"{x.mean():.{nd}f} ± {x.std(ddof=1):.{nd}f}"


def handle(m):
    parts = m.group(1).split(":")
    kind, args = parts[0], parts[1:]
    if kind == "table":
        with open(f"{ROOT}/reports/tables/{args[0]}.md") as fh:
            return fh.read()
    if kind == "diag":
        meth, b, col = args[0], float(args[1]), args[2]
        x = D[(D.method == meth) & (D.budget == b)][col]
        if len(args) > 3 and args[3] == "raw":  # counts (e.g. empty groups), not fractions
            return fmt(x, "mean", 1)
        return fmt(x, args[3] if len(args) > 3 else "mean", 100)
    if kind == "epicf":
        x = E[E.medoid_frac == float(args[0])][args[1]]
        return fmt(x, args[2] if len(args) > 2 else "mean", 100)
    if kind == "craigord":
        x = D[(D.method == "craig") & (D.budget == float(args[0]))][args[1]]
        return fmt(x, "mean", 1, 2 if "rank" in args[1] else 1)
    if kind == "purity":
        x = P[P.tag == args[0]].drop_duplicates("seed", keep="last")[args[1]]
        return fmt(x, args[2] if len(args) > 2 else "mean", 100)
    if kind == "nP":  # number of seeds behind a purity tag
        return str(int(P[P.tag == args[0]].seed.nunique()))
    if kind == "trainA":
        c, meth, b, col = float(args[0]), args[1], float(args[2]), args[3]
        x = A[(A["corr"] == c) & (A.method == meth) & (A.budget == b)][col]
        return fmt(x, args[4] if len(args) > 4 else "pm", 1, 0 if col == "n_minority_sel" else 1)
    if kind == "ref":
        c, meth, col = float(args[0]), args[1], args[2]
        x = R[(R["corr"] == c) & (R.method == meth)]
        if meth == "spare":
            x = x[x.warmup == 1]
        return fmt(x[col], args[3] if len(args) > 3 else "pm")
    if kind == "B":
        if args[1] == "test_wga_t50":  # test WGA snapshot at t = 50 (no model selection)
            x = pd.Series([next((h["test_wga"] for h in hh if abs(h["t"] - 50) < 1e-6), None)
                           for hh in B[B.name == args[0]].history])
            return fmt(x, args[2] if len(args) > 2 else "pm")
        if args[1] == "test_wga_late":  # mean test WGA over t >= 55 (no model selection)
            x = pd.Series([np.mean([h["test_wga"] for h in hh if h["t"] >= 55 - 1e-9])
                           for hh in B[B.name == args[0]].history])
            return fmt(x, args[2] if len(args) > 2 else "pm")
        if args[1] == "test_wga_final":  # test WGA at the horizon (no model selection)
            x = pd.Series([hh[-1]["test_wga"] for hh in B[B.name == args[0]].history])
            return fmt(x, args[2] if len(args) > 2 else "pm")
        if args[1] == "first80":  # first eval time with test WGA >= 80, per seed
            ts = [next((h["t"] for h in hh if h["test_wga"] >= 80), None) for hh in B[B.name == args[0]].history]
            return " and ".join("never" if t is None else f"{t:.0f}" for t in ts)
        x = B[B.name == args[0]][args[1]]
        mode = args[2] if len(args) > 2 else "pm"
        if mode == "x100":
            return fmt(x, "pm", 100)
        if mode == "3":
            return fmt(x, "mean", 1, 3)
        if mode == "0":
            return fmt(x, "mean", 1, 0)
        return fmt(x, mode)
    if kind == "Bu":
        x = B[B.name == args[0]]
        vals = []
        for u, sc in zip(x.updates_per_client, x.slow_clients):
            ks = sc if args[1] == "slow" else [k for k in range(len(u)) if k not in sc]
            vals.append(np.mean([u[k] for k in ks]))
        return f"{np.mean(vals):.0f}"
    if kind == "Bpur":  # federated-SPARE cluster purity over all Task B runs: Bpur:min|max (x100)
        v = [r.get("purity") for r in B.spare_info if isinstance(r, dict) and r.get("purity") is not None]
        return f"{(min(v) if args[0] == 'min' else max(v)) * 100:.1f}"
    if kind == "nB":
        return str(int((B.name == args[0]).sum()))
    if kind == "nA":
        c, meth, b = float(args[0]), args[1], float(args[2])
        return str(int(((A["corr"] == c) & (A.method == meth) & (A.budget == b)).sum()))
    raise ValueError(kind)


def render(src, dst):
    with open(f"{ROOT}/reports/src/{src}") as fh:
        text = fh.read()
    missing = []

    def safe(m):
        try:
            return handle(m)
        except Exception as e:  # leave a visible marker rather than inventing a number
            missing.append(m.group(1))
            return f"**[MISSING: {m.group(1)}]**"

    out = re.sub(r"\{\{([^}]+)\}\}", safe, text)
    with open(f"{ROOT}/reports/{dst}", "w") as fh:
        fh.write(out)
    print(f"rendered reports/{dst}; missing placeholders: {missing if missing else 'none'}")
    return missing


def pdf(md_name, margin="0.75in"):
    pdf_name = md_name.replace(".md", ".pdf")
    cmd = ["pandoc", md_name, "-o", pdf_name, "--pdf-engine=xelatex", "--resource-path=.:..",
           "-V", f"geometry:margin={margin}", "-V", "fontsize=10pt", "-V", "mainfont=Helvetica",
           "-V", "colorlinks=true", "-V", "tables=true",
           "-H", "src/header.tex"]
    r = subprocess.run(cmd, cwd=f"{ROOT}/reports", capture_output=True, text=True)
    print(pdf_name, "OK" if r.returncode == 0 else r.stderr[-2000:])


if __name__ == "__main__":
    import sys
    targets = sys.argv[1:] or ["A", "B"]
    if "A" in targets:
        render("taskA_summary.md", "taskA_summary.md")
        pdf("taskA_summary.md")
    if "G" in targets:
        render("group_update.md", "one_page.md")  # one-page group update -> reports/one_page.pdf
        pdf("one_page.md", margin="0.55in")
    if "B" in targets and os.path.exists(f"{ROOT}/reports/src/taskB_extended_summary.md"):
        render("taskB_extended_summary.md", "taskB_extended_summary.md")
        pdf("taskB_extended_summary.md")
