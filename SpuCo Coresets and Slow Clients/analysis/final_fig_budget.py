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

# ---- coverage/mass diagnostics (tag final_w1, 1-epoch warm-up, 5 seeds) -> figs/coverage_mass.pdf
D = pd.DataFrame([json.loads(l) for l in open(f"{R}/results/taskA/diagnostics.jsonl") if l.strip()])
D = D[D.tag == "final_w1"]
MM = [("random", "Random", "#6a4ce2", "D"), ("craig", "CRAIG", "#00b894", "^"), ("epic", "EPIC", "#f2a600", "v"),
      ("el2n_easy", "EL2N-easy", "#ee7fac", "P"), ("strat_random_equal", "Quota (inferred groups)", "#257de0", "o")]
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.5))
for m, lab, col, mk in MM:
    d = D[(D["corr"] == 0.99) & (D.method == m)].groupby("budget")
    x = np.log10(np.array(list(d.groups)) * 100)
    axs[0].plot(x, 100 * d.minority_kept_frac.mean(), color=col, marker=mk, ms=4, lw=1.5, label=lab)
    if m != "el2n_easy":  # mass 0 cannot be shown on a log axis
        axs[1].plot(x, 100 * d.minority_mass_gamma.mean(), color=col, marker=mk, ms=4, lw=1.5, label=lab)
axs[1].axhline(1.0, ls="--", color="#6b6b6b", lw=1)
axs[1].text(np.log10(1), 1.08, "full-data minority rate (1%)", fontsize=7, color="#6b6b6b")
axs[1].set_yscale("log"); axs[1].set_ylim(0.4, 1.6)
axs[0].set_ylabel("minority examples kept (%)"); axs[1].set_ylabel("minority mass (%)")
for ax in axs:
    ax.set_xticks(np.log10([1, 2, 5, 10, 20])); ax.set_xticklabels(["1", "2", "5", "10", "20"])
    ax.set_xlabel("budget (% of training data)"); ax.grid(alpha=.3)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axs[0].legend(fontsize=7, frameon=False)
fig.tight_layout(); fig.savefig(f"{R}/reports/final/figs/coverage_mass.pdf")
