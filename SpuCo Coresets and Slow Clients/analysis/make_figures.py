"""Report figures, built from results files only. Usage: python analysis/make_figures.py"""
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# validated default categorical palette (dataviz skill), fixed order
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "axes.titlesize": 10, "axes.titlecolor": INK, "figure.dpi": 150, "savefig.bbox": "tight"})


def jl(path):
    path = f"{ROOT}/{path}"
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path) as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


def save(fig, path):
    os.makedirs(os.path.dirname(f"{ROOT}/{path}"), exist_ok=True)
    fig.savefig(f"{ROOT}/{path}")
    plt.close(fig)
    print("wrote", path)


def taskA_kept():
    d = jl("results/taskA/diagnostics.jsonl")
    d = d[d.tag == "main"]
    series = [("random", "Random"), ("craig", "CRAIG"), ("epic", "EPIC"), ("el2n_easy", "EL2N-easy"),
              ("el2n_hard", "EL2N-hard"), ("strat_random_equal", "Strat. random (equal)"),
              ("gcfl_equal", "GC-FL (equal)")]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    for i, (m, lab) in enumerate(series):
        x = d[d.method == m].groupby("budget")
        b = np.array(sorted(d.budget.unique()))
        for ax, col in zip(axes, ["minority_kept_frac", "minority_mass_gamma"]):
            mu = x[col].mean().reindex(b).values * 100
            sd = x[col].std().reindex(b).values * 100
            if col == "minority_mass_gamma":  # log axis: floor at 0.01% so zero mass stays visible
                mu, sd = np.maximum(mu, 0.01), np.zeros_like(sd)
            ax.plot(b * 100, mu, color=C[i], lw=2, marker="o", ms=4, label=lab)
            if col != "minority_mass_gamma":
                ax.fill_between(b * 100, mu - sd, mu + sd, color=C[i], alpha=0.12, lw=0)
    axes[0].plot([5, 30], [5, 30], color=INK2, lw=1, ls="--")
    axes[0].text(22, 15, "random ≈ budget", color=INK2, fontsize=8, rotation=0)
    axes[0].set(xlabel="Budget (% of training set)", ylabel="Minority examples kept (%)",
                title="Which points are kept")
    base = d.minority_base_rate.iloc[0] * 100
    axes[1].axhline(base, color=INK2, lw=1, ls="--")
    axes[1].text(30, base * 1.15, "full-data rate", color=INK2, va="bottom", fontsize=8, ha="right")
    axes[1].set(xlabel="Budget (% of training set)", ylabel="Minority mass, CRAIG-style weights (%, log)",
                title="How much weight they get")
    axes[1].set_yscale("log")
    axes[1].set_ylim(0.007, 150)
    axes[0].legend(loc="upper left", bbox_to_anchor=(0, -0.22), ncol=4, fontsize=8)
    fig.suptitle("SpuCoMNIST, corr 0.95, 3 seeds (mean ± std)", color=INK2, fontsize=8, y=1.0)
    save(fig, "figures/taskA/minority_kept_and_mass.png")


def taskA_heatmap():
    d = jl("results/taskA/diagnostics.jsonl")
    d = d[(d.tag == "main") & (d.seed == 0) & (d.budget == 0.05)]
    ms = [("random", "Random"), ("craig", "CRAIG"), ("epic", "EPIC"), ("gcfl_equal", "GC-FL (equal)")]
    fig, axes = plt.subplots(1, 4, figsize=(10, 2.8))
    for ax, (m, lab) in zip(axes, ms):
        g = np.array(d[d.method == m].group_counts.iloc[0]).reshape(5, 5)
        im = ax.imshow(np.log10(g + 1), cmap="Blues", vmin=0, vmax=3)
        for i in range(5):
            for j in range(5):
                ax.text(j, i, str(g[i, j]), ha="center", va="center", fontsize=7,
                        color="#ffffff" if np.log10(g[i, j] + 1) > 1.8 else INK)
        ax.set_title(lab)
        ax.set_xticks(range(5))
        ax.set_yticks(range(5))
        ax.set_xlabel("background colour")
        ax.grid(False)
        if ax is axes[0]:
            ax.set_ylabel("class")
    fig.suptitle("Selected examples per group at 5% budget (corr 0.95, seed 0); off-diagonal = minority groups",
                 color=INK2, fontsize=8)
    save(fig, "figures/taskA/group_heatmap_5pct.png")


def taskA_wga(corr):
    A = jl("results/taskA/train.jsonl")
    A = A[(A["corr"] == corr) & (A.protocol == "equal_step") & (A.warmup == 1)]
    if len(A) == 0:
        return
    methods = [m for m in ["random+spare", "epic", "epic+spare", "craig+spare", "gcfl_equal", "strat_random_equal"]
               if m in set(A.method)]
    labels = {"random+spare": "Random + SPARE", "epic": "EPIC", "epic+spare": "EPIC + SPARE",
              "craig+spare": "CRAIG + SPARE", "gcfl_equal": "GC-FL (equal)", "strat_random_equal": "Strat. random (equal)"}
    budgets = sorted(A.budget.unique())
    fig, ax = plt.subplots(figsize=(6.4, 0.45 * len(methods) + 1.2))
    for bi, b in enumerate(budgets):
        for mi, m in enumerate(methods):
            x = A[(A.method == m) & (A.budget == b)].test_wga.values
            yy = mi + (bi - (len(budgets) - 1) / 2) * 0.28
            ax.scatter(x, [yy] * len(x), color=C[bi], s=22, zorder=3, label=f"{int(b * 100)}% budget" if mi == 0 else None)
            if len(x):
                ax.plot([x.mean()] * 2, [yy - 0.11, yy + 0.11], color=C[bi], lw=2)
    R = jl("results/central_refs.jsonl")
    sp = R[(R["corr"] == corr) & (R.method == "spare") & (R.warmup == 1)].test_wga
    if len(sp):
        ax.axvline(sp.mean(), color=INK2, ls="--", lw=1)
        ax.text(sp.mean() - 1, -0.75, "full-data SPARE ", color=INK2, fontsize=8, ha="right")
    ax.set_yticks(range(len(methods)))
    ax.set_yticklabels([labels[m] for m in methods])
    ax.set_xlabel("Test worst-group accuracy (%)  (dots = seeds, bar = mean)")
    ax.set_xlim(-3, 100)
    ax.set_ylim(-1, len(methods) - 0.5)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title(f"Training on the selected subset (corr {corr}, equal-step)")
    save(fig, f"figures/taskA/wga_train_c{corr}.png")


def taskB_curves(out="aligned", names=None, fname="wga_vs_time"):
    B = jl(f"results/taskB/{out}.jsonl")
    if len(B) == 0:
        return
    names = names or list(dict.fromkeys(B.name))
    names = [n for n in names if n in set(B.name)][:8]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for i, n in enumerate(names):
        x = B[B.name == n]
        H = [pd.DataFrame(h).set_index("t").test_wga for h in x.history]
        H = pd.concat(H, axis=1)
        mu = H.mean(1)
        ax.plot(mu.index, mu.values, color=C[i], lw=2, label=f"{n} (n={len(x)})")
    ax.set(xlabel="Simulated time (fast-client local epochs)", ylabel="Test WGA (%)",
           title="Worst-group accuracy over simulated time (mean over seeds)")
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), fontsize=8)
    save(fig, f"figures/taskB/{fname}.png")


if __name__ == "__main__":
    taskA_kept()
    taskA_heatmap()
    for c in [0.99, 0.95]:
        taskA_wga(c)
    taskB_curves(names=["async+fedSPARE, slow=majority", "async+fedSPARE, slow=minority", "+1/rate scaling",
                        "+group-weighted cache", "+fewer local steps (slow), scaled", "+GC-FL coreset (slow)",
                        "+strat. random (slow)", "+EPIC subset (slow)"])


def group_update_bar():
    """Compact summary chart for the one-page group update (Task B, from results/taskB/aligned.jsonl)."""
    B = jl("results/taskB/aligned.jsonl")
    rows = [("No fix", "async+fedSPARE, slow=minority", "none"),
            ("Server fix: 1/rate scaling", "+1/rate scaling", "server"),
            ("Server fix: cache latest models", "+group-weighted cache", "server"),
            ("Less work: EPIC-style subset", "+EPIC subset (slow)", "work"),
            ("Less work: our coreset (GC-FL)", "+GC-FL coreset (slow)", "work"),
            ("Less work: simply fewer local steps", "+fewer local steps (slow), scaled", "work")]
    col = {"none": "#ec4647", "server": "#9aa4b2", "work": "#257de0"}
    def late(n):  # mean test WGA over t >= 55 per seed (no model selection; async runs oscillate)
        return pd.Series([np.mean([h["test_wga"] for h in hh if h["t"] >= 55 - 1e-9]) for hh in B[B.name == n].history])

    ctl = late("async+fedSPARE, slow=majority").mean()
    fig, ax = plt.subplots(figsize=(6.6, 2.3))
    for i, (lab, n, kind) in enumerate(rows):
        x = late(n)
        ax.barh(i, x.mean(), color=col[kind], height=0.62)
        import matplotlib.patheffects as pe
        ax.text(x.mean() + 1.2, i, f"{x.mean():.0f}%", va="center", fontsize=8, color=INK,
                path_effects=[pe.withStroke(linewidth=3, foreground="white")], zorder=4)
    ax.axvline(ctl, color=INK2, ls="--", lw=1)
    ax.text(ctl, len(rows) - 0.35, f"goal: {ctl:.0f}% (minority on fast clients)", ha="right", fontsize=7.5,
            color=INK2)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows], fontsize=8.5)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.6, len(rows) - 0.1)
    ax.set_xlabel("Test worst-group accuracy (%), mean over t ≥ 55 (no model selection) · mean of 2 seeds",
                  fontsize=8.5)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=col["server"], label="fix on the server"),
                       Patch(color=col["work"], label="slow clients do less work")],
              loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2, fontsize=7.5)
    save(fig, "figures/group_update_bar.png")


if __name__ == "__main__":
    group_update_bar()


def slide_taskA_bar():
    """Slide 13 chart: WGA with 5% of the data at corr 0.99 (from results/taskA/train.jsonl + central refs)."""
    A = jl("results/taskA/train.jsonl")
    A = A[(A["corr"] == 0.99) & (A.protocol == "equal_step") & (A.budget == 0.05) & (A.warmup == 1)]
    R = jl("results/central_refs.jsonl")
    sp = R[(R["corr"] == 0.99) & (R.method == "spare") & (R.warmup == 1)].test_wga
    PURPLE, LIGHT, GREY = "#6c63b5", "#b9b4dc", "#7f7f8a"
    rows = [("Full-data SPARE (100% of data)", sp, GREY),
            ("Group budget + random picks", A[A.method == "strat_random_equal"].test_wga, PURPLE),
            ("Group budget + GC-FL picks", A[A.method == "gcfl_equal"].test_wga, PURPLE),
            ("CRAIG + SPARE weights", A[A.method == "craig+spare"].test_wga, LIGHT),
            ("EPIC + SPARE weights", A[A.method == "epic+spare"].test_wga, LIGHT),
            ("Random 5% + SPARE weights", A[A.method == "random+spare"].test_wga, LIGHT)]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    n = len(rows)
    for i, (lab, x, c) in enumerate(rows):
        y = n - 1 - i
        m = x.mean()
        ax.barh(y, m, color=c, height=0.62, zorder=2)
        sd = f" ± {x.std(ddof=1):.1f}" if len(x) > 1 else ""
        ax.text(m + 1.5, y, f"{m:.1f}", va="center", fontsize=9.5, fontweight="bold", color=INK)
        ax.text(m + 1.5 + 2.6 * len(f"{m:.1f}"), y, sd, va="center", fontsize=8, color=INK2)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=9.5, color=INK)
    ax.set_xlim(0, 100)
    ax.set_xlabel("Worst-group accuracy (%), mean ± std over 2 seeds", fontsize=9)
    ax.grid(axis="y", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GREY, label="reference (all data)"),
                       Patch(color=PURPLE, label="group-aware (ours)"),
                       Patch(color=LIGHT, label="standard selection")],
              loc="upper center", bbox_to_anchor=(0.42, -0.2), ncol=3, fontsize=8.5)
    fig.savefig(f"{ROOT}/figures/slides/taskA_wga_5pct.png", dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("wrote figures/slides/taskA_wga_5pct.png")


if __name__ == "__main__":
    os.makedirs(f"{ROOT}/figures/slides", exist_ok=True)
    slide_taskA_bar()
