"""Paper-sized vector figures for the NeurIPS-style report -> ../report/figs/*.pdf (5.5in text width)."""
import json, glob, os, re, collections
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "report", "figs"); os.makedirs(OUT, exist_ok=True)
INK, MUTED, GRID = "#1f1f1f", "#5c5c5c", "#e3e3e3"
C = {"fs": "#257de0", "rate": "#f47230", "cache": "#00a383", "other": "#a3a3a3"}
LABEL = {"fs": "fed. SPARE (or true groups)", "rate": "+ 1/rate", "cache": "+ group cache", "other": "baselines / ERM"}
plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                     "mathtext.fontset": "stix", "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5,
                     "xtick.labelsize": 6.8, "ytick.labelsize": 6.8, "legend.fontsize": 7,
                     "axes.edgecolor": "#bdbdbd", "axes.linewidth": 0.6, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.5, "axes.spines.top": False, "axes.spines.right": False,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2, "ytick.major.size": 2,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.02, "pdf.fonttype": 42})

os.chdir(HERE)
R = [json.load(open(f)) for f in glob.glob("results/*.json")]


def kind(cell):
    if re.search(r"erm|cvar|fedbuff|fsw|ace|cache_size|cache_uniform|hogwild|pp_", cell):
        return "other"
    if "cache" in cell: return "cache"
    if "rate" in cell: return "rate"
    return "fs"


# ---- Figure: sweep (correlation x slowness) ----
cells = collections.defaultdict(list)
for r in R:
    m = re.match(r"c([\d.]+)_f(\d+)_(fs|rate|cache)$", r["cell"]) if r["block"] == "B" else None
    if m: cells[(float(m[1]), int(m[2]), m[3])].append(r["selected"]["wga"] * 100)
corrs = sorted({c for c, _, _ in cells})
fig, axs = plt.subplots(1, len(corrs), figsize=(5.5, 1.6), sharey=True)
for ax, c in zip(axs, corrs):
    for meth in ["fs", "rate", "cache"]:
        pts = sorted((f, np.mean(v), np.std(v, ddof=1)) for (cc, f, mm), v in cells.items() if cc == c and mm == meth)
        if not pts: continue
        f_, mu, sd = map(np.array, zip(*pts))
        ax.fill_between(f_, np.clip(mu - sd, 0, 100), np.clip(mu + sd, 0, 100), color=C[meth], alpha=0.15, lw=0)
        ax.plot(f_, mu, "-o", color=C[meth], lw=1.3, ms=3.2, mec="white", mew=0.6, label=LABEL[meth])
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(["1", "2", "5", "10"]); ax.minorticks_off()
    ax.set_title(f"$\\rho = {c}$", loc="left", pad=2)
axs[0].set_ylabel("test WGA (%)"); axs[0].set_ylim(-3, 100); axs[0].set_yticks([0, 25, 50, 75, 100])
fig.supxlabel("slow factor $f$ of the minority-holding clients (log scale)", y=-0.06, fontsize=7.5)
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.10), handlelength=1.6)
fig.subplots_adjust(wspace=0.12)
fig.savefig(f"{OUT}/sweep.pdf"); plt.close(fig)

# ---- Figure: rho_eff vs rho_eff^w ----
rows = [r for r in R if "rho_eff_w" in r and r["block"] != "E"]
w = np.array([r["selected"]["wga"] * 100 for r in rows])
x1 = np.array([r["eff_spurious_corr"] for r in rows]); x2 = np.array([r["rho_eff_w"] for r in rows])
k = [kind(r["cell"]) for r in rows]
fig, axs = plt.subplots(1, 2, figsize=(5.5, 1.7), sharey=True)
for ax, x, name in [(axs[0], x1, r"$\rho_{\mathrm{eff}}$ (update counts)"),
                    (axs[1], x2, r"$\rho^{w}_{\mathrm{eff}}$ (share of the server model)")]:
    for kk in ["other", "fs", "rate", "cache"]:
        i = [j for j, v in enumerate(k) if v == kk]
        ax.scatter(x[i], w[i], s=11, c=C[kk], edgecolors="white", linewidths=0.4, label=LABEL[kk], zorder=3)
    s = spearmanr(w, x)[0]
    ax.set_xlabel(name, labelpad=1); ax.text(0.03, 0.04, f"Spearman $r_s = {s:+.2f}$", transform=ax.transAxes, fontsize=7.2, color=INK, bbox=dict(fc="white", ec="none", pad=1))
axs[0].set_ylabel("test WGA (%)"); axs[0].set_ylim(-4, 100); axs[0].set_yticks([0, 25, 50, 75, 100])
h, l = axs[1].get_legend_handles_labels()
fig.legend(h, l, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.10), handlelength=1.0)
fig.subplots_adjust(wspace=0.08)
fig.savefig(f"{OUT}/rho.pdf"); plt.close(fig)
print(len(rows), "runs; spearman", spearmanr(w, x1)[0], spearmanr(w, x2)[0])

# ---- Figure (appendix): best-validation vs last checkpoint ----
pick = [("B/c0.95_f1_fs", "async fed. SPARE, none slow"),
        ("B/c0.95_f5_rate", "+ 1/rate, minority slow 5$\\times$"),
        ("B/c0.95_f5_cache", "+ group cache, minority slow 5$\\times$"),
        ("C/fsw_fs", "FedStaleWeight, minority slow 5$\\times$"),
        ("C/pp_mean_fs", "FedAvg, minority in 20% of rounds"),
        ("C/pp_fedau_fs", "FedAU, minority in 20% of rounds"),
        ("E/k50_federated", "50 clients, 20% per round"),
        ("D/fedavg_oracle", "FedAvg, true-group balanced")]
by = collections.defaultdict(list)
for r in R: by[r["id"].rsplit("/", 1)[0]].append(r)
fig, ax = plt.subplots(figsize=(5.0, 2.0))
ys = []
for yi, (cid, lab) in enumerate(pick[::-1]):
    b = np.mean([r["selected"]["wga"] * 100 for r in by[cid]]); l = np.mean([r["final"]["wga"] * 100 for r in by[cid]])
    ax.plot([l, b], [yi, yi], color=GRID, lw=2.2, zorder=1, solid_capstyle="round")
    ax.scatter([b], [yi], s=16, c=C["fs"], edgecolors="white", linewidths=0.5, zorder=3, label="best-validation checkpoint" if not ys else None)
    ax.scatter([l], [yi], s=16, c=C["rate"], edgecolors="white", linewidths=0.5, zorder=3, label="last checkpoint" if not ys else None)
    ax.text(101, yi, f"{b:.0f} $\\rightarrow$ {l:.0f}", va="center", fontsize=6.8, color=MUTED)
    ys.append((yi, lab))
ax.set_yticks([y for y, _ in ys]); ax.set_yticklabels([l for _, l in ys], color=INK)
ax.set_xlim(-2, 100); ax.set_xlabel("test WGA (%), mean of 3 seeds"); ax.grid(axis="y", visible=False)
ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
fig.savefig(f"{OUT}/bestlast.pdf"); plt.close(fig)
print(os.listdir(OUT))
