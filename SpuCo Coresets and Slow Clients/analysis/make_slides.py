"""Slide-ready images for the group deck (subset-selection part). Content-only panels (no title band):
paste each under the slide's own title. All numbers come from results/ and the cached warm-up context.

Usage: .venv/bin/python analysis/make_slides.py   -> figures/slides/*.png
"""
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
OUT = f"{ROOT}/figures/slides"

# deck style: lavender band deck, purple accent, dark ink
INK, MUTED, GRID = "#1f1f2e", "#5f6170", "#e6e6ea"
PURPLE, LIGHT, GREY, ORANGE, RED = "#6c63b5", "#b9b4dc", "#8a8a96", "#e8833a", "#d64545"
MAJ = "#c9c9d3"
plt.rcParams.update({"font.family": "Arial", "font.size": 13, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": INK, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titlesize": 15, "axes.titleweight": "bold",
                     "axes.titlecolor": INK, "legend.frameon": False, "savefig.dpi": 220,
                     "savefig.facecolor": "white"})
W, H = 10, 4.9  # slide body area in inches (16:9 slide minus the title band)


def jl(p):
    with open(f"{ROOT}/{p}") as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


def save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    fig.savefig(f"{OUT}/{name}", bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    print("wrote", f"figures/slides/{name}")


# ---------------------------------------------------------------- slide 12: what each method keeps (real data)
def what_each_keeps(cls=0, frac=0.05, seed=0):
    from experiments.common import load_D, warmup_context
    from selection.methods import METHODS
    D = load_D(0.95)
    ctx = warmup_context(D, 0.95, seed, 2, verbose=False)
    y, mino, F = ctx["y"], ctx["minority"], ctx["feat"]
    idx = np.where(y == cls)[0]
    # 2-D view of the 5-D gradient features (PCA on this class)
    X = F[idx] - F[idx].mean(0)
    U, S, Vt = np.linalg.svd(X, full_matrices=False)
    Z = X @ Vt[:2].T
    pos = {g: i for i, g in enumerate(idx)}
    rng = np.random.RandomState(0)
    jit = rng.normal(0, 0.012, Z.shape)  # tiny jitter so stacked points stay visible
    Zj = Z + jit
    m = mino[idx]

    sel = {k: METHODS[k](ctx, frac, seed) for k in ["craig", "epic", "gcfl_equal"]}
    from selection.methods import epic_filter
    dropped = epic_filter(ctx, 0.1, seed)

    fig, axes = plt.subplots(1, 4, figsize=(W, 3.35), sharex=True, sharey=True)
    titles = ["Full data", "CRAIG keeps…", "EPIC drops…", "Ours keeps…"]
    subs = ["one class; each dot = one image",
            "dot size = weight it gets",
            "× = removed as 'suspicious'",
            "every group gets a quota"]
    for ax, t, sub in zip(axes, titles, subs):
        ax.scatter(Zj[~m, 0], Zj[~m, 1], s=4, color=MAJ, lw=0, zorder=1)
        ax.scatter(Zj[m, 0], Zj[m, 1], s=4, color="#f3c49d", lw=0, zorder=1)
        ax.set_title(t, loc="left", fontsize=14)
        ax.text(0, 1.0, sub, transform=ax.transAxes, fontsize=10, color=MUTED, va="bottom")
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_facecolor("#fafafc")
    # full data: emphasise minority
    axes[0].scatter(Zj[m, 0], Zj[m, 1], s=9, color=ORANGE, lw=0, zorder=2)
    # CRAIG: size by gamma
    o = sel["craig"]
    ii = np.array([pos[g] for g in o["idx"] if g in pos])
    gm = np.array([w for g, w in zip(o["idx"], o["gamma"]) if g in pos])
    mm = m[ii]
    sz = 6 + 120 * np.sqrt(gm / gm.max())
    axes[1].scatter(Zj[ii[~mm], 0], Zj[ii[~mm], 1], s=sz[~mm], color=GREY, alpha=0.75, lw=0, zorder=2)
    axes[1].scatter(Zj[ii[mm], 0], Zj[ii[mm], 1], s=sz[mm], color=ORANGE, lw=0, zorder=3)
    # EPIC: dropped points
    dd = np.array([pos[g] for g in dropped if g in pos])
    dm = m[dd]
    axes[2].scatter(Zj[dd[dm], 0], Zj[dd[dm], 1], s=22, marker="x", color=RED, lw=1.1, zorder=3)
    axes[2].scatter(Zj[dd[~dm], 0], Zj[dd[~dm], 1], s=22, marker="x", color=GREY, lw=1.1, zorder=3)
    # ours
    o = sel["gcfl_equal"]
    ii = np.array([pos[g] for g in o["idx"] if g in pos])
    mm = m[ii]
    axes[3].scatter(Zj[ii[~mm], 0], Zj[ii[~mm], 1], s=14, color=GREY, lw=0, zorder=2)
    axes[3].scatter(Zj[ii[mm], 0], Zj[ii[mm], 1], s=14, color=PURPLE, lw=0, zorder=3)
    # legend row
    from matplotlib.lines import Line2D
    h = [Line2D([], [], marker="o", ls="", color=MAJ, ms=7, label="common images (digit on its usual colour)"),
         Line2D([], [], marker="o", ls="", color=ORANGE, ms=7, label="rare images (minority groups)"),
         Line2D([], [], marker="x", ls="", color=RED, ms=7, mew=1.5, label="rare image removed by EPIC")]
    fig.legend(handles=h, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.06), fontsize=11)
    fig.text(0.0, -0.13, "Real data: class {0,1} of SpuCoMNIST (95% correlation), gradient features from a 2-epoch "
             "model, projected to 2-D; budget 5% (EPIC: 10% medoids). Rare images sit apart from the common ones.",
             fontsize=9.5, color=MUTED)
    fig.subplots_adjust(wspace=0.06)
    save(fig, "s12_what_each_method_keeps.png")


# ---------------------------------------------------------------- slide 13a: kept vs weight + EPIC composition
def kept_vs_weight():
    d = jl("results/taskA/diagnostics.jsonl")
    d = d[(d.tag == "main") & (d.budget == 0.05)]
    e = jl("results/taskA/epic_filter.jsonl")
    e = e[(e.tag == "main") & (e.medoid_frac == 0.05)]
    base = d.minority_base_rate.mean() * 100
    meth = [("random", "Random"), ("craig", "CRAIG"), ("epic", "EPIC"), ("gcfl_equal", "Ours\n(group quota)")]
    kept = [d[d.method == k].minority_kept_frac.mean() * 100 for k, _ in meth]
    mass = [d[d.method == k].minority_mass_weights.mean() * 100 for k, _ in meth]

    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.04, 0.17, 0.55, 0.68])
    x = np.arange(len(meth))
    b1 = ax.bar(x - 0.2, kept, 0.38, color=LIGHT, label="rare images kept (% of all rare images)")
    b2 = ax.bar(x + 0.2, mass, 0.38, color=PURPLE, label="weight they get in training (% of total)")
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2, f"{r.get_height():.0f}%", ha="center",
                    fontsize=12, fontweight="bold", color=INK)
    ax.axhline(base, color=MUTED, ls="--", lw=1)
    ax.text(3.62, base + 1.2, f"rare images = {base:.0f}% of the data", ha="right", fontsize=10, color=MUTED)
    ax.set_xticks(x)
    ax.set_xticklabels([n for _, n in meth], fontsize=13)
    ax.set_ylim(0, 72)
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_title("Keeping rare images ≠ giving them a voice", loc="left", fontsize=16)
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.0), fontsize=10.5)
    ax.annotate("CRAIG keeps half of them…\n…but they get 5% of the weight", xy=(1.2, mass[1] + 1), xytext=(1.25, 40),
                fontsize=10.5, color=INK, ha="left", arrowprops=dict(arrowstyle="->", color=MUTED, lw=1))

    # EPIC: who gets thrown out
    ax2 = fig.add_axes([0.66, 0.30, 0.32, 0.42])
    share = e.minority_share_of_dropped.mean() * 100
    rows = [("All training data", base), ("Points EPIC throws out", share)]
    for i, (lab, v) in enumerate(rows[::-1]):
        ax2.barh(i, v, color=RED if i == 0 else ORANGE, height=0.55)
        ax2.barh(i, 100 - v, left=v, color=MAJ, height=0.55)
        ax2.text(v + 2 if v < 50 else v - 2, i, f"{v:.0f}% rare", va="center", fontsize=12, fontweight="bold",
                 color=INK if v < 50 else "white", ha="left" if v < 50 else "right")
    ax2.set_yticks([0, 1])
    ax2.set_yticklabels([r[0] for r in rows[::-1]], fontsize=11.5)
    ax2.set_xlim(0, 100)
    ax2.set_xticks([])
    ax2.spines["bottom"].set_visible(False)
    ax2.set_title("EPIC mostly deletes the rare images", loc="left", fontsize=14)
    fig.text(0.04, 0.02, f"Diagnostics before training: 95% correlation, 5% budget, mean of {d.seed.nunique()} seeds. "
             "'Ours' weight includes SPARE up-weighting.", fontsize=9.5, color=MUTED)
    save(fig, "s13a_kept_vs_weight.png")


# ---------------------------------------------------------------- slide 13b: WGA results + when the budget binds
def wga_results():
    A = jl("results/taskA/train.jsonl")
    A = A[A.protocol == "equal_step"]
    R = jl("results/central_refs.jsonl")
    sp99 = R[(R["corr"] == 0.99) & (R.method == "spare") & (R.warmup == 1)].test_wga
    a = A[(A["corr"] == 0.99) & (A.budget == 0.05)]
    rows = [("Full-data SPARE (100%)", sp99, GREY),
            ("Group quota + random picks", a[a.method == "strat_random_equal"].test_wga, PURPLE),
            ("Group quota + smart picks (GC-FL)", a[a.method == "gcfl_equal"].test_wga, PURPLE),
            ("CRAIG", a[a.method == "craig+spare"].test_wga, LIGHT),
            ("EPIC", a[a.method == "epic+spare"].test_wga, LIGHT),
            ("Random 5%", a[a.method == "random+spare"].test_wga, LIGHT)]
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.25, 0.16, 0.36, 0.70])
    n = len(rows)
    for i, (lab, x, c) in enumerate(rows):
        yy = n - 1 - i
        ax.barh(yy, x.mean(), color=c, height=0.64)
        ax.text(x.mean() + 1.5, yy, f"{x.mean():.0f}", va="center", fontsize=13, fontweight="bold", color=INK)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=12)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("worst-group accuracy (%)", fontsize=11, color=MUTED)
    ax.set_title("Train on 5% of the data (99% correlation)", loc="left", fontsize=15, x=-0.62)
    ax.axvline(sp99.mean(), color=GREY, ls=":", lw=1)

    # when the budget binds: 0.95 corr, 2% vs 5%
    ax2 = fig.add_axes([0.72, 0.16, 0.27, 0.60])
    b = A[A["corr"] == 0.95]
    ms = [("random+spare", "Random", LIGHT), ("craig+spare", "CRAIG", "#8f88c9"),
          ("strat_random_equal", "Quota +\nrandom", "#4f4796"), ("gcfl_equal", "Quota +\nGC-FL", PURPLE)]
    xs = np.arange(2)
    wdt = 0.2
    for j, (k, lab, c) in enumerate(ms):
        vals = [b[(b.method == k) & (b.budget == bb)].test_wga.mean() for bb in (0.02, 0.05)]
        ax2.bar(xs + (j - 1.5) * wdt, vals, wdt * 0.92, color=c, label=lab.replace("\n", " "))
    ax2.set_xticks(xs)
    ax2.set_xticklabels(["2% of data", "5% of data"], fontsize=12)
    ax2.set_ylim(0, 100)
    ax2.set_yticks([0, 50, 100])
    ax2.tick_params(axis="y", labelsize=10)
    ax2.set_title("Tighter budget (95% corr.)", loc="left", fontsize=14)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=9.5)
    q = b[(b.budget == 0.02)]
    g2, s2 = q[q.method == "gcfl_equal"].test_wga.mean(), q[q.method == "strat_random_equal"].test_wga.mean()
    ax2.text(0.0, 1.03, f"smart picks help only when the quota is tight: {g2:.0f} vs {s2:.0f}", transform=ax2.transAxes,
             fontsize=9.5, color=MUTED)
    fig.text(0.0, 0.0, f"Preliminary: mean of 2 seeds, LeNet on SpuCoMNIST; every subset trained for the same number "
             "of steps. Seed spread is large for EPIC (±28) and GC-FL (±11) at 99%.", fontsize=9.5, color=MUTED)
    save(fig, "s13b_wga_results.png")


# ---------------------------------------------------------------- backup: subset selection on slow clients (async FL)
def async_backup():
    B = jl("results/taskB/aligned.jsonl")
    rows = [("No fix", "async+fedSPARE, slow=minority", RED),
            ("Server: 1/rate scaling", "+1/rate scaling", GREY),
            ("Server: cache latest models", "+group-weighted cache", GREY),
            ("Slow clients: EPIC subset", "+EPIC subset (slow)", LIGHT),
            ("Slow clients: our coreset", "+GC-FL coreset (slow)", PURPLE),
            ("Slow clients: fewer local steps", "+fewer local steps (slow), scaled", PURPLE)]
    ctl = B[B.name == "async+fedSPARE, slow=majority"].test_wga.mean()
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.28, 0.16, 0.42, 0.72])
    n = len(rows)
    for i, (lab, nm, c) in enumerate(rows):
        x = B[B.name == nm].test_wga
        ax.barh(n - 1 - i, x.mean(), color=c, height=0.62)
        ax.text(x.mean() + 1.5, n - 1 - i, f"{x.mean():.0f}", va="center", fontsize=13, fontweight="bold", color=INK)
    ax.axvline(ctl, color=MUTED, ls="--", lw=1)
    ax.text(ctl, n - 0.35, f"goal {ctl:.0f}", ha="center", fontsize=10, color=MUTED)
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=12)
    ax.set_xlim(0, 100)
    ax.set_xticks([0, 50, 100])
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("worst-group accuracy (%)", fontsize=11, color=MUTED)
    ax.set_title("Minority data on 5×-slower clients", loc="left", fontsize=15, x=-0.62)
    u = lambda nm: int(round(np.mean([np.mean([uu[k] for k in sc]) for uu, sc in
                                      zip(B[B.name == nm].updates_per_client, B[B.name == nm].slow_clients)])))
    fig.text(0.74, 0.70, "Idea: give slow clients\nless work per round", fontsize=14, fontweight="bold", color=INK)
    fig.text(0.74, 0.50, f"updates from slow clients\n{u('async+fedSPARE, slow=minority')} → "
             f"{u('+fewer local steps (slow), scaled')} (fewer steps)\n{u('async+fedSPARE, slow=minority')} → "
             f"{u('+GC-FL coreset (slow)')} (our coreset)", fontsize=11.5, color=INK, va="top")
    fig.text(0.74, 0.25, "Choosing a coreset costs the\nslow client time, so the\nsimplest fix wins.", fontsize=11.5,
             color=MUTED, va="top")
    fig.text(0.0, 0.0, "Backup / extension. Our reimplementation of the async-FL setup (95% correlation, 10 clients, "
             "mean of 2 seeds); not directly comparable with the numbers on slide 7.", fontsize=9.5, color=MUTED)
    save(fig, "backup_async_fl_less_work.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["s12", "s13a", "s13b", "backup"]
    if "s12" in which:
        what_each_keeps()
    if "s13a" in which:
        kept_vs_weight()
    if "s13b" in which:
        wga_results()
    if "backup" in which:
        async_backup()


def scatter_panels(cls=0, frac=0.05, seed=0):
    """Four text-free square panels for the HTML deck (labels live in the slide)."""
    from experiments.common import load_D, warmup_context
    from selection.methods import METHODS, epic_filter
    D = load_D(0.95)
    ctx = warmup_context(D, 0.95, seed, 2, verbose=False)
    y, mino, F = ctx["y"], ctx["minority"], ctx["feat"]
    idx = np.where(y == cls)[0]
    X = F[idx] - F[idx].mean(0)
    Vt = np.linalg.svd(X, full_matrices=False)[2]
    Z = X @ Vt[:2].T + np.random.RandomState(0).normal(0, 0.012, (len(idx), 2))
    pos = {g: i for i, g in enumerate(idx)}
    m = mino[idx]
    lim = (Z[:, 0].min() - 0.08, Z[:, 0].max() + 0.08, Z[:, 1].min() - 0.08, Z[:, 1].max() + 0.08)

    def base(faint=True):
        fig = plt.figure(figsize=(4, 4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[2], lim[3])
        ax.axis("off")
        fig.patch.set_facecolor("#f4f3fa")
        a = 0.45 if faint else 1
        ax.scatter(Z[~m, 0], Z[~m, 1], s=7, color=MAJ, lw=0, alpha=a)
        ax.scatter(Z[m, 0], Z[m, 1], s=7, color="#f3c49d" if faint else ORANGE, lw=0, alpha=1 if not faint else 0.8)
        return fig, ax

    def sv(fig, name):
        fig.savefig(f"{OUT}/{name}", dpi=200, facecolor=fig.get_facecolor())
        plt.close(fig)
        print("wrote", name)

    os.makedirs(OUT, exist_ok=True)
    fig, ax = base(faint=False)
    ax.scatter(Z[m, 0], Z[m, 1], s=16, color=ORANGE, lw=0)
    sv(fig, "panel_full.png")

    o = METHODS["craig"](ctx, frac, seed)
    ii = np.array([pos[g] for g in o["idx"] if g in pos])
    gm = np.array([w for g, w in zip(o["idx"], o["gamma"]) if g in pos])
    mm = m[ii]
    sz = 3 + 900 * np.sqrt(gm / gm.max())
    fig, ax = base()
    ax.scatter(Z[ii[~mm], 0], Z[ii[~mm], 1], s=sz[~mm], color=GREY, alpha=0.8, lw=0)
    ax.scatter(Z[ii[mm], 0], Z[ii[mm], 1], s=sz[mm], color=ORANGE, lw=0)
    sv(fig, "panel_craig.png")

    dropped = epic_filter(ctx, 0.1, seed)
    dd = np.array([pos[g] for g in dropped if g in pos])
    dm = m[dd]
    fig, ax = base()
    ax.scatter(Z[dd[~dm], 0], Z[dd[~dm], 1], s=40, marker="x", color=GREY, lw=1.6)
    ax.scatter(Z[dd[dm], 0], Z[dd[dm], 1], s=40, marker="x", color=RED, lw=1.6)
    sv(fig, "panel_epic.png")

    o = METHODS["gcfl_equal"](ctx, frac, seed)
    ii = np.array([pos[g] for g in o["idx"] if g in pos])
    mm = m[ii]
    fig, ax = base()
    ax.scatter(Z[ii[~mm], 0], Z[ii[~mm], 1], s=26, color=GREY, lw=0)
    ax.scatter(Z[ii[mm], 0], Z[ii[mm], 1], s=26, color=PURPLE, lw=0)
    sv(fig, "panel_ours.png")


if __name__ == "__main__" and "panels" in sys.argv:
    scatter_panels()
