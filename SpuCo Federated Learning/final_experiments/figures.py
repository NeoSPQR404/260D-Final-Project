"""Report figures from results/*.json -> figs/*.png (re-run any time; uses whatever seeds are done)."""
import json, glob, os, re, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

os.makedirs("figs", exist_ok=True)
INK, MUTED, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
C = {"fs": "#257de0", "rate": "#f47230", "cache": "#00b894", "other": "#a3a3a3"}
LABEL = {"fs": "fed. SPARE (or true groups)", "rate": "+ 1/rate", "cache": "+ group cache", "other": "baselines / ERM / other"}
plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.8, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 100, "savefig.dpi": 200, "savefig.bbox": "tight"})

R = [json.load(open(f)) for f in glob.glob("results/*.json")]


def kind(cell):
    if re.search(r"erm|cvar|fedbuff|fsw|ace|cache_size|cache_uniform|hogwild|pp_", cell):
        return "other"
    if "cache" in cell: return "cache"
    if "rate" in cell: return "rate"
    return "fs"


# ---------- Fig 1: rho_eff vs rho_eff^w as predictors of WGA ----------
rows = [r for r in R if "rho_eff_w" in r and r["block"] != "E"]
w = np.array([r["selected"]["wga"] * 100 for r in rows])
x1 = np.array([r["eff_spurious_corr"] for r in rows]); x2 = np.array([r["rho_eff_w"] for r in rows])
k = [kind(r["cell"]) for r in rows]
fig, axs = plt.subplots(1, 2, figsize=(9.2, 3.8), sharey=True)
for ax, x, name in [(axs[0], x1, r"$\rho_{\mathrm{eff}}$  (unweighted, counts only)"),
                    (axs[1], x2, r"$\rho^{w}_{\mathrm{eff}}$  (weighted by share of the server model)")]:
    for kk in ["other", "fs", "rate", "cache"]:
        i = [j for j, v in enumerate(k) if v == kk]
        ax.scatter(x[i], w[i], s=46, c=C[kk], edgecolors="white", linewidths=1.2, label=LABEL[kk], zorder=3)
    s = spearmanr(w, x)[0]
    ax.set_xlabel(name); ax.set_title(f"Spearman with WGA = {s:+.2f}", loc="left", fontsize=10.5)
axs[0].set_ylabel("worst-group accuracy (%)"); axs[0].set_ylim(-4, 100)
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.15))
fig.suptitle(f"Which effective correlation predicts worst-group accuracy?  ({len(rows)} async runs, all seeds so far)",
             x=0.01, y=1.06, ha="left", fontsize=11.5, color=INK)
fig.savefig("figs/fig1_rho_vs_rhow.png"); plt.close(fig)

# ---------- Fig 2: correlation x slowness sweep ----------
cells = collections.defaultdict(list)
for r in R:
    m = re.match(r"c([\d.]+)_f(\d+)_(fs|rate|cache)$", r["cell"]) if r["block"] == "B" else None
    if m: cells[(float(m[1]), int(m[2]), m[3])].append(r["selected"]["wga"] * 100)
corrs = sorted({c for c, _, _ in cells})
fig, axs = plt.subplots(1, len(corrs), figsize=(2.6 * len(corrs) + 0.6, 3.4), sharey=True)
for ax, c in zip(axs, corrs):
    for meth in ["fs", "rate", "cache"]:
        pts = sorted((f, np.mean(v), np.std(v, ddof=1) if len(v) > 1 else 0, len(v)) for (cc, f, mm), v in cells.items() if cc == c and mm == meth)
        if not pts: continue
        f_, mu, sd, n = map(np.array, zip(*pts))
        ax.fill_between(f_, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=C[meth], alpha=0.14, lw=0)
        ax.plot(f_, mu, "-o", color=C[meth], lw=2, ms=6, mec="white", mew=1.2, label=LABEL[meth])
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(["1", "2", "5", "10"])
    ax.minorticks_off(); ax.set_title(f"correlation ρ = {c}", loc="left", fontsize=10.5)
    ax.set_xlabel("minority clients slow by ×f")
axs[0].set_ylabel("worst-group accuracy (%)"); axs[0].set_ylim(-4, 100)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.2))
fig.suptitle("Slowing the minority clients: plain fed. SPARE collapses by 5×; the group cache holds at 5× and degrades at 10× (mean ± sd, 3 seeds)",
             x=0.01, y=1.06, ha="left", fontsize=11.5, color=INK)
fig.savefig("figs/fig2_sweep.png"); plt.close(fig)

# ---------- Fig 3: best-validation checkpoint vs last checkpoint ----------
pick = [("B/c0.95_f1_fs", "async fed. SPARE, none slow"),
        ("B/c0.95_f5_rate", "async + 1/rate, minority slow ×5"),
        ("B/c0.95_f5_cache", "async + group cache, minority slow ×5"),
        ("C/fsw_fs", "FedStaleWeight, minority slow ×5"),
        ("C/pp_mean_fs", "FedAvg 20% participation"),
        ("C/pp_fedau_fs", "FedAU 20% participation"),
        ("E/k50_federated", "50 clients, fed. SPARE"),
        ("A/fedavg_fedspare", "FedAvg + fed. SPARE (full participation)")]
by = collections.defaultdict(list)
for r in R: by[r["id"].rsplit("/", 1)[0]].append(r)
fig, ax = plt.subplots(figsize=(7.6, 3.6))
ys = []
for yi, (cid, lab) in enumerate(pick[::-1]):
    if cid not in by: continue
    b = np.mean([r["selected"]["wga"] * 100 for r in by[cid]]); l = np.mean([r["final"]["wga"] * 100 for r in by[cid]])
    ax.plot([l, b], [yi, yi], color=GRID, lw=3, zorder=1, solid_capstyle="round")
    ax.scatter([b], [yi], s=60, c=C["fs"], edgecolors="white", linewidths=1.2, zorder=3, label="best-validation checkpoint" if not ys else None)
    ax.scatter([l], [yi], s=60, c=C["rate"], edgecolors="white", linewidths=1.2, zorder=3, label="last checkpoint" if not ys else None)
    ax.text(102, yi, f"{b:.0f} → {l:.0f}  (n={len(by[cid])})", va="center", fontsize=8.5, color=MUTED)
    ys.append((yi, lab))
ax.set_yticks([y for y, _ in ys]); ax.set_yticklabels([l for _, l in ys], color=INK)
ax.set_xlim(-3, 100); ax.set_xlabel("worst-group accuracy (%), mean over seeds"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, fontsize=8.5, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.savefig("figs/fig3_best_vs_last.png"); plt.close(fig)
print("wrote", sorted(os.listdir("figs")), "|", len(rows), "async runs in fig1")
