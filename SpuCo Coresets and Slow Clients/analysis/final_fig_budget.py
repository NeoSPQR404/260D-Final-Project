"""WGA vs budget (corr 0.99 and 0.95), from results/taskA/train.jsonl (1-epoch warm-up rows only) -> reports/final/figs/budget.pdf"""
import json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A = pd.DataFrame([json.loads(l) for l in open(f"{R}/results/taskA/train.jsonl") if l.strip()])
A = A[(A.warmup == 1) & (A.protocol == "equal_step")]
C = pd.DataFrame([json.loads(l) for l in open(f"{R}/results/central_refs.jsonl") if l.strip()])
M = [("strat_random_equal", "Quota, random picks", "#257de0", "o"), ("gcfl_equal", "Quota, facility location (GC-FL)", "#f47230", "s"),
     ("craig+spare", "CRAIG + SPARE weights", "#00b894", "^"), ("random+spare", "Random + SPARE weights", "#6a4ce2", "D")]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.6), sharey=True)
for ax, corr in zip(axs, [0.99, 0.95]):
    for m, lab, col, mk in M:
        g = A[(A.corr == corr) & (A.method == m)].groupby("budget").test_wga.agg(["mean", "std"])
        ax.errorbar(np.log10(g.index.astype(float) * 100), g["mean"], yerr=g["std"].fillna(0), label=lab, color=col, marker=mk, ms=4, capsize=2, lw=1.5)
    s = C[(C.corr == corr) & (C.method == "spare") & (C.warmup == 1)].test_wga.mean()
    ax.axhline(s, ls="--", color="#6b6b6b", lw=1, label="Full-data SPARE")
    ax.set_xticks(np.log10([1, 2, 5, 10, 20])); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_title(f"$\\rho$ = {corr}", fontsize=9); ax.set_xlabel("budget (% of training data)"); ax.grid(alpha=.3)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axs[0].set_ylabel("test WGA (%)")
axs[1].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout(); fig.savefig(f"{R}/reports/final/figs/budget.pdf")
