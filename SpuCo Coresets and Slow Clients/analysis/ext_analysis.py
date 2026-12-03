"""Tables, figures and key numbers for the data-selection extensions, all from results/ext/*.jsonl.

Writes reports/tables/ext_*.md, figures/ext/*.png and reports/tables/ext_numbers.json.
Usage: python analysis/ext_analysis.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TAB = f"{ROOT}/reports/tables"
FIG = f"{ROOT}/figures/ext"
os.makedirs(TAB, exist_ok=True)
os.makedirs(FIG, exist_ok=True)
# validated categorical palette (fixed order), text/grid inks
C = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK, INK2, GRID = "#1f1f1f", "#6b6b6b", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "lines.linewidth": 2})
NUM = {}


def jl(name):
    f = f"{ROOT}/results/ext/{name}.jsonl"
    if not os.path.exists(f):
        return pd.DataFrame()
    return pd.DataFrame([json.loads(l) for l in open(f) if l.strip()])


def ms(x, nd=1, scale=1.0):
    x = np.asarray([v for v in x if v is not None and v == v], float) * scale
    if len(x) == 0:
        return "–"
    if len(x) == 1:
        return f"{x[0]:.{nd}f}"
    return f"{x.mean():.{nd}f} ± {x.std(ddof=1):.{nd}f}"


def md(df):
    cols = list(df.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        out.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(out) + "\n"


def write(name, text):
    with open(f"{TAB}/{name}.md", "w") as fh:
        fh.write(text)


SPEC_LABEL = {"snap@0.25": "snapshot 0.25 ep", "snap@0.5": "snapshot 0.5 ep", "snap@1": "snapshot 1 ep",
              "snap@2": "snapshot 2 ep", "snap@3": "snapshot 3 ep", "snap@5": "snapshot 5 ep",
              "traj@0-1": "trajectory 0–1 ep", "traj@0-2": "trajectory 0–2 ep", "traj@0-5": "trajectory 0–5 ep",
              "traj@1-5": "trajectory 1–5 ep", "loss@0-5": "loss trajectory 0–5 ep"}


# ------------------------------------------------------------------ E1 purity
def purity():
    P = jl("purity")
    if P.empty:
        return
    P = P.drop_duplicates(["corr", "eta", "seed", "arch", "spec"], keep="last")
    rows = []
    for spec in SPEC_LABEL:
        r = {"Grouping features": SPEC_LABEL[spec]}
        for arch in ["lenet", "tiny"]:
            for corr in [0.95, 0.99]:
                q = P[(P.spec == spec) & (P.arch == arch) & (P["corr"] == corr) & (P.eta == 0)]
                r[f"{'LeNet' if arch == 'lenet' else 'TinyNet'} c{corr}"] = ms(q.minority_recall, scale=100)
                NUM[f"rec_{arch}_{corr}_{spec}"] = float(q.minority_recall.mean() * 100) if len(q) else None
                NUM[f"pur_{arch}_{corr}_{spec}"] = float(q.purity.mean() * 100) if len(q) else None
        rows.append(r)
    n = P[(P.eta == 0)].groupby(["corr", "arch", "spec"]).seed.nunique().min()
    write("ext_purity", f"Minority recall (%) of SPARE-style group inference: share of true minority examples that land "
          f"in a cluster dominated by a minority group (mean ± std over {n} seeds; no label noise).\n\n"
          + md(pd.DataFrame(rows)))
    # costs
    for arch in ["lenet", "tiny"]:
        q = P[(P.arch == arch)].drop_duplicates(["corr", "eta", "seed"])
        NUM[f"traj_time_{arch}"] = float(q.traj_train_time_s.mean())
        NUM[f"params_{arch}"] = int(q.n_params.iloc[0])
    # noise impersonation
    rows = []
    for (corr, eta), q in P[P.eta > 0].groupby(["corr", "eta"]):
        for spec in ["snap@1", "traj@0-5"]:
            for arch in ["lenet", "tiny"]:
                z = q[(q.spec == spec) & (q.arch == arch)]
                if z.empty:
                    continue
                rows.append({"Corr.": corr, "Noise": f"{eta:.0%}", "Proxy": arch, "Grouping": SPEC_LABEL[spec],
                             "Minority recall (%)": ms(z.minority_recall, scale=100),
                             "Noisy examples in minority clusters (%)": ms(z.noisy_in_minority_clusters, scale=100),
                             "Noise share of minority clusters (%)": ms(z.noise_share_of_minority_clusters, scale=100)})
                NUM[f"noisein_{corr}_{eta}_{arch}_{spec}"] = float(z.noisy_in_minority_clusters.mean() * 100)
                NUM[f"noiseshare_{corr}_{eta}_{arch}_{spec}"] = float(z.noise_share_of_minority_clusters.mean() * 100)
    if rows:
        write("ext_noise_clusters", "Flipped labels impersonate minority groups: share of noisy examples that SPARE "
              "puts into minority clusters (which it then upsamples).\n\n" + md(pd.DataFrame(rows)))

    # figure: minority recall vs snapshot epoch, trajectory as horizontal reference
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    ep = [0.25, 0.5, 1, 2, 3, 5]
    for ax, corr in zip(axes, [0.95, 0.99]):
        for i, (arch, lab) in enumerate([("lenet", "LeNet"), ("tiny", "TinyNet proxy")]):
            q = P[(P.arch == arch) & (P["corr"] == corr) & (P.eta == 0)]
            m = [q[q.spec == f"snap@{e if e not in (1, 2, 3, 5) else int(e)}"].minority_recall.mean() * 100 for e in ep]
            sd = [q[q.spec == f"snap@{e if e not in (1, 2, 3, 5) else int(e)}"].minority_recall.std() * 100 for e in ep]
            ax.errorbar(ep, m, yerr=sd, color=C[i], marker="o", ms=6, capsize=3, label=f"{lab}: snapshot at epoch")
            t = q[q.spec == "traj@0-5"].minority_recall.mean() * 100
            ax.axhline(t, color=C[i], ls="--", lw=1.5, label=f"{lab}: trajectory 0–5 ep")
        ax.set_xscale("log")
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
        ax.set_xticks(ep)
        ax.set_xticklabels(["¼", "½", "1", "2", "3", "5"])
        ax.set_xlabel("warm-up epochs before clustering")
        ax.set_title(f"correlation {corr}", color=INK, fontsize=10)
        ax.set_ylim(0, 105)
    axes[0].set_ylabel("minority recall (%)")
    axes[1].legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/e1_recall_vs_warmup.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ E1/E2 training
GLAB = {("snap@1", "lenet"): "LeNet snapshot @1 ep (tuned warm-up)", ("snap@5", "lenet"): "LeNet snapshot @5 ep",
        ("traj@0-5", "lenet"): "LeNet trajectory 0–5 ep [ours]", ("snap@1", "tiny"): "TinyNet snapshot @1 ep",
        ("traj@0-5", "tiny"): "TinyNet trajectory 0–5 ep [ours]",
        ("snap@1|p1", "lenet"): "LeNet snapshot @1 ep, p=1", ("snap@5|p1", "lenet"): "LeNet snapshot @5 ep, p=1",
        ("traj@0-5|p1", "lenet"): "LeNet trajectory 0–5 ep, p=1 [ours]",
        ("traj@0-5|p1", "tiny"): "TinyNet trajectory 0–5 ep, p=1 [ours]"}
MLAB = {"strat_random_equal": "Strat. random", "gcfl_equal": "GC-FL", "full_spare": "SPARE (full data)",
        "full_erm": "ERM (full data)", "epic+spare": "EPIC + SPARE"}
FLAB = {"none": "no filter", "oracle": "oracle (true noise labels)", "gmm_erm": "DivideMix-style GMM on ERM loss",
        "traj_gmm": "trajectory GMM in minority clusters [ours]",
        "traj_persist": "trajectory persistence rule [ours]"}


def train_tables():
    T = jl("train")
    if T.empty:
        return
    T = T.drop_duplicates(["corr", "eta", "seed", "budget", "method", "grouping", "arch", "filter"], keep="last")
    e1 = T[(T.tag == "e1")]
    rows = []
    for (g, a), lab in GLAB.items():
        for m in ["strat_random_equal", "gcfl_equal"]:
            q = e1[(e1.grouping == g) & (e1.arch == a) & (e1.method == m)]
            if q.empty:
                continue
            rows.append({"Group inference": lab, "Method": MLAB[m], "seeds": len(q), "WGA (%)": ms(q.test_wga),
                         "Avg acc. (%)": ms(q.test_avg_acc), "# minority kept": ms(q.n_minority_sel, 0)})
            NUM[f"e1_{g}_{a}_{m}"] = float(q.test_wga.mean())
            NUM[f"e1_{g}_{a}_{m}_sd"] = float(q.test_wga.std(ddof=1)) if len(q) > 1 else 0.0
    if rows:
        write("ext_e1_train", "Corr 0.95, 2% budget, equal-step protocol (SGD steps of 20 full-data epochs), test "
              "metrics at the best-validation-WGA checkpoint.\n\n" + md(pd.DataFrame(rows)))
    # figure E1: WGA by group inference (p = 1 rows + default snapshot@5)
    bars = [("snap@1|p1", "lenet", "snapshot @1 ep\n(tuned warm-up)"), ("snap@5|p1", "lenet", "snapshot @5 ep"),
            ("traj@0-5|p1", "lenet", "trajectory 0–5 ep\nLeNet [ours]"),
            ("traj@0-5|p1", "tiny", "trajectory 0–5 ep\nTinyNet proxy [ours]")]
    if not e1.empty:
        fig, ax = plt.subplots(figsize=(8, 3.2))
        for j, (m, lab) in enumerate([("strat_random_equal", "Strat. random"), ("gcfl_equal", "GC-FL")]):
            xs, ys, es = [], [], []
            for i, (g, a, _) in enumerate(bars):
                q = e1[(e1.grouping == g) & (e1.arch == a) & (e1.method == m)]
                if q.empty:
                    continue
                xs.append(i + (j - 0.5) * 0.36)
                ys.append(q.test_wga.mean())
                es.append(q.test_wga.std(ddof=1) if len(q) > 1 else 0)
            ax.bar(xs, ys, 0.34, yerr=es, color=C[j], label=lab, capsize=3, edgecolor="white", linewidth=1)
            for x, y in zip(xs, ys):
                ax.text(x, 2, f"{y:.0f}", ha="center", va="bottom", fontsize=8, color="white")
        ax.set_xticks(range(len(bars)))
        ax.set_xticklabels([b[2] for b in bars], fontsize=8.5)
        ax.set_ylabel("test WGA (%)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=8, loc="upper right")
        fig.tight_layout()
        fig.savefig(f"{FIG}/e1_wga_by_grouping.png", dpi=200)
        plt.close(fig)
    for tag in ["e2", "e2p1"]:
        e2_tables(T, tag)


def e2_tables(T, tag):
    sfx = "" if tag == "e2" else "_p1"
    e2 = T[(T.tag == tag)]
    if e2.empty:
        return
    for eta in sorted(e2.eta.unique()):
        rows = []
        q0 = e2[e2.eta == eta]
        for (b, m) in [(1.0, "full_erm"), (1.0, "full_spare"), (0.05, "epic+spare"), (0.05, "strat_random_equal"),
                       (0.05, "gcfl_equal")]:
            for f in FLAB:
                q = q0[(q0.budget == b) & (q0.method == m) & (q0["filter"] == f)]
                if q.empty:
                    continue
                rows.append({"Method": MLAB[m], "Budget": f"{b:.0%}", "Noise filter": FLAB[f], "seeds": len(q),
                             "WGA (%)": ms(q.test_wga), "Avg acc. (%)": ms(q.test_avg_acc),
                             "Noise mass (%)": ms(q.noise_mass, scale=100),
                             "Minority mass (%)": ms(q.minority_mass, scale=100),
                             "Noise removed (%)": ms(q.noise_removed_frac, scale=100) if eta > 0 else "–",
                             "Minority removed (%)": ms(q.minority_removed_frac, scale=100)})
                k = f"{tag}_{eta}_{b}_{m}_{f}"
                NUM[k] = float(q.test_wga.mean())
                NUM[k + "_sd"] = float(q.test_wga.std(ddof=1)) if len(q) > 1 else 0.0
                NUM[k + "_nmass"] = float(q.noise_mass.mean() * 100)
                NUM[k + "_mmass"] = float(q.minority_mass.mean() * 100)
                NUM[k + "_minrm"] = float(q.minority_removed_frac.mean() * 100)
                if eta > 0:
                    NUM[k + "_noiserm"] = float(q.noise_removed_frac.mean() * 100)
        if rows:
            write(f"ext_e2_train_eta{eta}{sfx}", f"Corr 0.95, label noise {eta:.0%} (train only), equal-step protocol"
                  + ("; SPARE power fixed to p = 1" if sfx else "; SPARE's default silhouette-based power") + ". "
                  "Mass = share of the training sampling weight carried by noisy / true-minority examples.\n\n"
                  + md(pd.DataFrame(rows)))
    # figure E2
    q0 = e2[e2.eta == 0.05]
    if not q0.empty:
        fig, ax = plt.subplots(figsize=(8.5, 3.4))
        groups = [(1.0, "full_spare"), (0.05, "strat_random_equal")] + ([(0.05, "gcfl_equal")] if tag == "e2" else [])
        FL_ALL = ["none", "gmm_erm", "traj_persist", "traj_gmm", "oracle"]  # fixed colour per filter
        fl = [f for f in FL_ALL if not q0[q0["filter"] == f].empty]
        wbar = 0.8 / len(fl)
        for j, f in enumerate(fl):
            cj = FL_ALL.index(f)
            xs, ys, es = [], [], []
            for i, (b, m) in enumerate(groups):
                q = q0[(q0.budget == b) & (q0.method == m) & (q0["filter"] == f)]
                if q.empty:
                    continue
                xs.append(i + (j - (len(fl) - 1) / 2) * (wbar + 0.01))
                ys.append(q.test_wga.mean())
                es.append(q.test_wga.std(ddof=1) if len(q) > 1 else 0)
            if not xs:
                continue
            ax.bar(xs, ys, wbar, yerr=es, color=C[cj], label=FLAB[f], capsize=2, edgecolor="white", linewidth=1)
        ax.set_xticks(range(len(groups)))
        ax.set_xticklabels(["SPARE, full data", "Strat. random, 5%", "GC-FL, 5%"][:len(groups)])
        ax.set_ylabel("test WGA (%)")
        ax.set_ylim(0, 100)
        ax.legend(fontsize=7.5, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.28))
        fig.tight_layout()
        fig.savefig(f"{FIG}/e2_wga_by_filter{sfx}.png", dpi=200)
        plt.close(fig)


# ------------------------------------------------------------------ E3 pruning
SCLAB = {"magnitude": "magnitude", "snip_random": "SNIP, random batch", "snip_balanced": "SNIP, group-balanced batch [ours]"}
FTLAB = {"none": "no fine-tuning", "full": "full data", "full_spare": "full data + SPARE", "rand5": "random 5%",
         "strat5": "group-balanced 5% [ours]"}


def prune():
    R = jl("prune")
    if R.empty:
        return
    R = R.drop_duplicates(["corr", "seed", "base", "sparsity", "score", "ft"], keep="last")
    for base in ["erm", "spare"]:
        q0 = R[R.base == base]
        if q0.empty:
            continue
        rows = []
        dense = q0.drop_duplicates("seed")
        NUM[f"prune_dense_{base}"] = float(dense.dense_test_wga.mean())
        for sp in sorted(q0.sparsity.unique()):
            for sc in SCLAB:
                r = {"Sparsity": f"{sp:.0%}", "Score": SCLAB[sc]}
                for ft in FTLAB:
                    q = q0[(q0.sparsity == sp) & (q0.score == sc) & (q0.ft == ft)]
                    r[FTLAB[ft]] = ms(q.test_wga)
                    if len(q):
                        NUM[f"prune_{base}_{sp}_{sc}_{ft}"] = float(q.test_wga.mean())
                        NUM[f"prune_{base}_{sp}_{sc}_{ft}_sd"] = float(q.test_wga.std(ddof=1)) if len(q) > 1 else 0.0
                        NUM[f"prune_{base}_{sp}_{sc}_{ft}_n"] = int(len(q))
                rows.append(r)
        n = q0.seed.nunique()
        write(f"ext_prune_{base}", f"Test WGA (%) after global unstructured pruning of {'an' if base == 'erm' else 'a'} {base.upper()}-trained LeNet "
              f"(corr 0.95; dense WGA {ms(dense.dense_test_wga)}), then fine-tuning with the mask fixed for "
              f"one full-data epoch of SGD steps (best-validation-WGA checkpoint); {n} seed(s).\n\n" + md(pd.DataFrame(rows)))
    # per-seed view at 90% sparsity (seed 2's SPARE clusters are impure -> all SPARE-weighted pipelines fail)
    rows = []
    q0 = R[R.sparsity == 0.9]
    for base in ["erm", "spare"]:
        for sc in SCLAB:
            for ft in FTLAB:
                q = q0[(q0.base == base) & (q0.score == sc) & (q0.ft == ft)].set_index("seed").test_wga
                rows.append({"Base": base.upper(), "Score": SCLAB[sc], "Fine-tuning": FTLAB[ft],
                             **{f"seed {s}": f"{q.get(s, float('nan')):.1f}" for s in sorted(R.seed.unique())}})
                for s_ in q.index:
                    NUM[f"prune90_{base}_{sc}_{ft}_s{s_}"] = float(q[s_])
                NUM[f"prune90s01_{base}_{sc}_{ft}"] = float(q[[i for i in q.index if i != 2]].mean())
    for b in ["erm", "spare"]:
        for s_, v in R[R.base == b].drop_duplicates("seed").set_index("seed").dense_test_wga.items():
            NUM[f"prune_dense_{b}_s{s_}"] = float(v)
    write("ext_prune_seeds90", "Test WGA (%) per seed at 90% sparsity.\n\n" + md(pd.DataFrame(rows)))
    # figure: WGA right after pruning vs sparsity, per score (SPARE base) + after strat5 FT
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    for ax, base in zip(axes, ["erm", "spare"]):
        q0 = R[(R.base == base) & (R.ft == "none")]
        for i, sc in enumerate(SCLAB):
            q = q0[q0.score == sc].groupby("sparsity").test_wga.agg(["mean", "std"]).reset_index()
            if q.empty:
                continue
            ax.errorbar(q.sparsity * 100, q["mean"], yerr=q["std"].fillna(0), color=C[i], marker="o", ms=6,
                        capsize=3, label=SCLAB[sc])
        d = R[R.base == base].drop_duplicates("seed").dense_test_wga.mean()
        ax.axhline(d, color=INK2, ls=":", lw=1.5, label="dense model")
        ax.set_title(f"{base.upper()}-trained LeNet, before fine-tuning", color=INK, fontsize=10)
        ax.set_xlabel("sparsity (%)")
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("test WGA (%)")
    axes[1].legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/e3_prune_wga.png", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.2), sharey=True)
    fts = ["none", "full", "rand5", "strat5", "full_spare"]
    for ax, base in zip(axes, ["erm", "spare"]):
        for j, sc in enumerate(SCLAB):
            xs, ys = [], []
            for i, ft in enumerate(fts):
                q = R[(R.base == base) & (R.sparsity == 0.9) & (R.score == sc) & (R.ft == ft)]  # all seeds
                x = i + (j - 1) * 0.27
                xs.append(x)
                ys.append(q.test_wga.mean())
                for s_, v in zip(q.seed, q.test_wga):  # per-seed dots; seed 2 (impure clusters) hollow
                    ax.scatter(x, v, s=14, zorder=3, facecolor="none" if s_ == 2 else INK, edgecolor=INK, linewidth=0.8)
            ax.bar(xs, ys, 0.25, color=C[j], label=SCLAB[sc], edgecolor="white", linewidth=1)
        ax.set_xticks(range(len(fts)))
        ax.set_xticklabels(["none", "full", "random\n5%", "balanced\n5%", "full +\nSPARE"], fontsize=8.5)
        ax.set_title(f"{base.upper()}-trained, 90% sparsity ({R.seed.nunique()} seeds)", color=INK, fontsize=10)
        ax.set_ylim(0, 100)
    axes[0].set_ylabel("test WGA after fine-tuning (%)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(f"{FIG}/e3_finetune_sets.png", dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    purity()
    train_tables()
    prune()
    with open(f"{TAB}/ext_numbers.json", "w") as fh:
        json.dump(NUM, fh, indent=1, sort_keys=True)
    print("wrote", len(NUM), "numbers;", sorted(os.listdir(TAB)))
