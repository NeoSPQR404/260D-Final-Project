"""Main-text figures of the final report, all read from results/ -> reports/final/figs/
  budget.pdf         WGA vs budget (rho 0.99 and 0.95), results/taskA/train.jsonl, 1-epoch warm-up rows
  coverage_mass.pdf  coverage / mass diagnostics, results/taskA/diagnostics.jsonl (tag final_w1)
  e1_recall.pdf      minority recall of SPARE clusters vs snapshot time, results/ext/purity.jsonl (rho 0.95)
Note: always index the correlation column as df["corr"]; df.corr is the DataFrame.corr method."""
import json, os
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 9, "legend.fontsize": 7,
                     "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "pdf.fonttype": 42})
R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = f"{R}/reports/final/figs"
jl = lambda p: pd.DataFrame([json.loads(l) for l in open(f"{R}/{p}") if l.strip()])
BUDGETS = [1, 2, 5, 10, 20]
def style(ax):
    ax.grid(alpha=.3)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
def budget_axis(ax):
    ax.set_xticks(np.log10(BUDGETS)); ax.set_xticklabels([str(b) for b in BUDGETS])
    ax.set_xlabel("budget (% of training data)")

# ---- WGA vs budget
A = jl("results/taskA/train.jsonl")
A = A[(A.warmup == 1) & (A.protocol == "equal_step")]
C = jl("results/central_refs.jsonl")
M = [("strat_random_equal", "Quota, random picks", "#257de0", "o"), ("gcfl_equal", "Quota, GC-FL", "#f47230", "s"),
     ("craig+spare", "CRAIG + SPARE weights", "#00b894", "^"), ("random+spare", "Random + SPARE weights", "#6a4ce2", "D")]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9), sharey=True)
for ax, corr in zip(axs, [0.99, 0.95]):
    for m, lab, col, mk in M:
        g = A[(A["corr"] == corr) & (A.method == m)].groupby("budget").test_wga.agg(["mean", "std"])
        assert len(g), (corr, m)
        ax.errorbar(np.log10(g.index.astype(float) * 100), g["mean"], yerr=g["std"].fillna(0), label=lab, color=col,
                    marker=mk, ms=4, capsize=2, lw=1.5)
    s = C[(C["corr"] == corr) & (C.method == "spare") & (C.warmup == 1)].test_wga
    assert len(s), corr
    ax.axhline(s.mean(), ls="--", color="#6b6b6b", lw=1, label="SPARE, full data")
    budget_axis(ax); style(ax)
    ax.set_title(f"$\\rho$ = {corr}"); ax.set_ylim(-3, 100)
axs[0].set_ylabel("test WGA (%)")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(f"{FIG}/budget.pdf"); plt.close(fig)

# ---- coverage / mass diagnostics (rho 0.99, 1-epoch warm-up, 5 seeds)
D = jl("results/taskA/diagnostics.jsonl")
D = D[(D.tag == "final_w1") & (D["corr"] == 0.99)]
MM = [("random", "Random", "#6a4ce2", "D", "-"), ("craig", "CRAIG", "#00b894", "^", "-"), ("epic", "EPIC", "#f2a600", "v", "-"),
      ("el2n_easy", "EL2N-easy", "#ee7fac", "P", "-"),
      ("strat_random_equal_unw", "Quota (uniform weights)", "#257de0", "o", "-"),
      ("strat_random_equal", "Quota + SPARE weights", "#257de0", "o", "--")]
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.9))
for m, lab, col, mk, ls in MM:
    d = D[D.method == m].groupby("budget")[["minority_kept_frac", "minority_mass_weights"]].mean()
    assert len(d), m
    x = np.log10(d.index.astype(float) * 100)
    if m != "strat_random_equal":  # same subset as the uniform-weight quota, so the same coverage
        axs[0].plot(x, 100 * d.minority_kept_frac, color=col, marker=mk, ms=4, lw=1.5, label=lab.replace(" (uniform weights)", ""))
    if m != "el2n_easy":  # mass 0 cannot be shown on a log axis
        axs[1].plot(x, 100 * d.minority_mass_weights, color=col, marker=mk, ms=4, lw=1.5, ls=ls, label=lab,
                    mfc="white" if ls == "--" else col)
axs[1].axhline(1.0, ls=":", color="#6b6b6b", lw=1)
axs[1].text(np.log10(20), 1.15, "full-data rate (1%)", fontsize=6.5, color="#6b6b6b", ha="right")
axs[1].set_yscale("log"); axs[1].set_ylim(0.4, 120)
axs[1].set_yticks([0.5, 1, 5, 20, 80]); axs[1].set_yticklabels(["0.5", "1", "5", "20", "80"])
axs[0].set_ylabel("minority examples kept (%)"); axs[1].set_ylabel("minority mass (%)")
axs[0].set_title("coverage"); axs[1].set_title("mass (each method's own weights)")
for ax in axs: budget_axis(ax); style(ax)
h, l = axs[1].get_legend_handles_labels()
h.insert(3, axs[0].get_lines()[3]); l.insert(3, "EL2N-easy (keeps none)")
fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.0))
fig.tight_layout(rect=(0, 0, 1, 0.84)); fig.savefig(f"{FIG}/coverage_mass.pdf"); plt.close(fig)

# ---- E1: minority recall vs snapshot time, rho 0.95 (at rho 0.99 recall stays >= 94%, appendix table)
P = jl("results/ext/purity.jsonl")
P = P.drop_duplicates(["corr", "eta", "seed", "arch", "spec"], keep="last")
P = P[(P.eta == 0) & (P["corr"] == 0.95)]
ep = [0.25, 0.5, 1, 2, 3, 5]
key = lambda e: f"snap@{int(e) if e >= 1 else e}"
fig, ax = plt.subplots(figsize=(3.6, 2.4))
for arch, lab, col in [("lenet", "LeNet", "#257de0"), ("tiny", "TinyNet proxy ($48\\times$ smaller)", "#f47230")]:
    q = P[P.arch == arch]
    m = [100 * q[q.spec == key(e)].minority_recall.mean() for e in ep]
    sd = [100 * q[q.spec == key(e)].minority_recall.std() for e in ep]
    ax.errorbar(ep, m, yerr=sd, color=col, marker="o", ms=4, capsize=2, lw=1.5, label=f"{lab}: snapshot")
    t = q[q.spec == "traj@0-5"].minority_recall
    assert len(t), arch
    ax.axhline(100 * t.mean(), color=col, ls="--", lw=1.2, label=f"{lab}: trajectory 0–5")
ax.set_xscale("log"); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
ax.set_xticks(ep); ax.set_xticklabels(["¼", "½", "1", "2", "3", "5"])
ax.set_xlabel("warm-up epochs before clustering"); ax.set_ylabel("minority recall (%)")
ax.set_ylim(0, 105); style(ax)
ax.legend(frameon=False, loc="lower left", fontsize=6.5)
fig.tight_layout(); fig.savefig(f"{FIG}/e1_recall.pdf"); plt.close(fig)
print("ok")
