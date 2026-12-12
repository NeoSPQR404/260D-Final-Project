"""Appendix generator for reports/final/paper_full.tex: results/**/*.jsonl -> reports/final/gen/*.tex and figs/*.pdf.
No number in the appendix is typed by hand.  Run: .venv/bin/python analysis/final_paper.py"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fp_common import jl, pm, put, tex_table, write_macros, plt, C, MK, FIG  # noqa: E402

LAB = {"random": "Random", "random+spare": "Random + SPARE", "craig": "CRAIG", "craig_unweighted": "CRAIG (unweighted)",
       "craig+spare": "CRAIG + SPARE", "epic": "EPIC", "epic+spare": "EPIC + SPARE", "el2n_hard": "EL2N-hard",
       "el2n_easy": "EL2N-easy", "strat_random_equal": "Quota, random picks", "gcfl_equal": "Quota, GC-FL",
       "strat_random_equal_unw": "Quota, random, unweighted", "gcfl_equal_unw": "Quota, GC-FL, unweighted",
       "gcfl_equal_cellunif": "Quota, GC-FL, cell-uniform w.", "oracle_gcfl": "Quota, GC-FL, true groups",
       "full_spare": "SPARE (full data)"}
FLT = {"none": "no filter", "oracle": "oracle", "traj_persist": "\\texttt{traj\\_persist}",
       "spare_disagree": "\\texttt{spare\\_disagree}", "gmm_erm": "loss GMM", "traj_gmm": "traj.\\ GMM",
       "disagree_epoch1": "disagree @1", "disagree_epoch2": "disagree @2", "disagree_epoch3": "disagree @3"}


def taskA():
    A = pd.concat([jl("results/taskA/train.jsonl")] + [jl(f"results/taskA/train_ctrl_s{s}.jsonl") for s in range(3)])
    A = A[(A.warmup == 1) & (A.protocol == "equal_step")]
    rows = []
    for corr in (0.99, 0.95):
        for m in ["random", "craig_unweighted", "random+spare", "craig+spare", "epic", "epic+spare", "strat_random_equal",
                  "strat_random_equal_unw", "gcfl_equal", "gcfl_equal_unw", "gcfl_equal_cellunif", "oracle_gcfl"]:
            d = A[(A["corr"] == corr) & (A.method == m)]
            if d.empty:
                continue
            cells = []
            for b in (0.01, 0.02, 0.05, 0.10, 0.20):
                x = d[d.budget == b].test_wga
                cells.append(pm(x) + (f"$_{{({len(x)})}}$" if len(x) else ""))
                put(f"A.{corr}.{m}.{b}", x)
            rows.append([f"{corr}", LAB[m]] + cells)
        rows.append("\\midrule")
    tex_table("tab_sweep", ["$\\rho$", "Method", "1\\%", "2\\%", "5\\%", "10\\%", "20\\%"], rows[:-1], "llccccc")

    D = jl("results/taskA/diagnostics.jsonl")
    D = D[D.tag == "final_w1"]
    rows = []
    for corr in (0.99, 0.95):
        for m in ["random", "craig", "craig_unweighted", "epic", "el2n_easy", "el2n_hard", "random+spare", "craig+spare",
                  "strat_random_equal", "gcfl_equal", "oracle_gcfl"]:
            r = [f"{corr}", LAB[m]]
            for b in (0.02, 0.05):
                d = D[(D["corr"] == corr) & (D.method == m) & (D.budget == b)]
                r += [pm(d.minority_kept_frac, scale=100), pm(d.minority_mass_weights, scale=100), pm(d.empty_groups)]
            rows.append(r)
        rows.append("\\midrule")
    tex_table("tab_diag", ["$\\rho$", "Method", "kept", "mass", "empty", "kept", "mass", "empty"], rows[:-1], "llcccccc",
              groups="& & \\multicolumn{3}{c}{budget 2\\%} & \\multicolumn{3}{c}{budget 5\\%} \\\\")


def e1():
    P = jl("results/ext/purity.jsonl")
    P = P[P.eta == 0]
    specs = ["snap@0.25", "snap@0.5", "snap@1", "snap@2", "snap@3", "snap@5", "traj@0-1", "traj@0-2", "traj@0-5", "traj@1-5"]
    rows = []
    for s in specs:
        r = [s.replace("snap@", "snapshot ").replace("traj@", "trajectory ") + " ep"]
        for arch in ("lenet", "tiny"):
            for corr in (0.95, 0.99):
                r.append(pm(P[(P.spec == s) & (P.arch == arch) & (P["corr"] == corr)].minority_recall, scale=100))
        rows.append(r)
    tex_table("tab_e1_recall", ["Features", "LeNet .95", "LeNet .99", "Tiny .95", "Tiny .99"], rows, "lcccc")

    T = pd.concat([jl("results/ext/train.jsonl"), jl("results/ext/train_final.jsonl")])
    T = T[T.tag.isin(["e1", "e1psnap"])]
    rows = []
    for gsp, arch, lab in [("snap@1", "lenet", "LeNet snapshot 1 ep, SPARE rule"), ("snap@1|p1", "lenet", "LeNet snapshot 1 ep, $p=1$"),
                           ("snap@5|p1", "lenet", "LeNet snapshot 5 ep, $p=1$"), ("traj@0-5", "lenet", "LeNet traj.\\ 0--5, SPARE rule"),
                           ("traj@0-5|p1", "lenet", "LeNet traj.\\ 0--5, $p=1$"), ("traj@0-5|psnap", "lenet", "LeNet traj.\\ 0--5, $p$ from snapshot"),
                           ("traj@0-5|p1", "tiny", "TinyNet traj.\\ 0--5, $p=1$"), ("traj@0-5|psnap", "tiny", "TinyNet traj.\\ 0--5, $p$ from snapshot")]:
            r = [lab]
            for m in ("strat_random_equal", "gcfl_equal"):
                d = T[(T.grouping == gsp) & (T.arch == arch) & (T.method == m)].sort_values("seed")
                r.append(pm(d.test_wga) + " \\scriptsize[" + ", ".join(f"{v:.0f}" for v in d.test_wga) + "]")
            rows.append(r)
    tex_table("tab_e1_train", ["Group inference", "Quota, random picks", "Quota, GC-FL"], rows, "lcc")


def e2():
    T = pd.concat([jl("results/ext/train.jsonl").assign(noise_seed=0), jl("results/ext/train_final.jsonl")])
    T["noise_seed"] = T["noise_seed"].fillna(0)
    T = T[T.grouping == "snap@1|p1"]
    settings = [(0.95, 0.05, 0, "T"), (0.95, 0.05, 1, "H (new draw)"), (0.95, 0.02, 0, "H"), (0.95, 0.10, 0, "H"),
                (0.97, 0.03, 0, "H"), (0.99, 0.01, 0, "H"), (0.99, 0.0, 0, "H")]
    rows = []
    for corr, eta, ns, st in settings:
        for m, b in (("full_spare", 1.0), ("strat_random_equal", 0.05)):
            r = [f"{corr}, {eta * 100:.0f}\\%" + (" (draw 1)" if ns else ""), st, "full" if b == 1 else "5\\%"]
            for f in ("none", "traj_persist", "spare_disagree", "oracle"):
                d = T[(T["corr"] == corr) & (T.eta == eta) & (T.noise_seed == ns) & (T.method == m) & (T.budget == b) & (T["filter"] == f)]
                if corr == 0.95 and eta == 0.05 and ns == 0 and f != "spare_disagree":
                    d = d[d.seed <= 2]
                r.append(pm(d.test_wga))
            rows.append(r)
    tex_table("tab_e2_full", ["$\\rho$, noise", "status", "data", "no filter", "\\texttt{traj\\_persist}",
                              "\\texttt{spare\\_disagree}", "oracle"], rows, "lllcccc")

    F = jl("results/ext/filter_diag.jsonl")
    fl = ["gmm_erm", "traj_persist", "disagree_epoch1", "disagree_epoch2", "spare_disagree"]
    sets = [(0.95, 0.02), (0.95, 0.05), (0.95, 0.10), (0.97, 0.03), (0.99, 0.01), (0.99, 0.0)]
    rows = []
    for corr, eta in sets:
        r = [f"{corr}, {eta * 100:.0f}\\%"]
        for f in fl:
            d = F[(F["corr"] == corr) & (F.eta == eta) & (F["filter"] == f)]
            nr = "--" if eta == 0 else f"{100 * d.noise_removed_frac.mean():.0f}"
            r.append(f"{nr} / {100 * d.minority_removed_frac.mean():.0f}")
        rows.append(r)
    tex_table("tab_e2_removal", ["$\\rho$, noise"] + [FLT[f] for f in fl], rows, "lccccc")

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.4), sharey=True)
    x = np.arange(len(sets))
    for ax, col, ttl in ((axs[0], "noise_removed_frac", "noise removed (%)"), (axs[1], "minority_removed_frac", "true minority removed (%)")):
        for j, f in enumerate(["gmm_erm", "traj_persist", "spare_disagree"]):
            v = [100 * F[(F["corr"] == c) & (F.eta == e) & (F["filter"] == f)][col].mean() for c, e in sets]
            ax.bar(x + (j - 1) * 0.27, v, 0.27, color=C[j], label=FLT[f].replace("\\texttt{", "").replace("}", "").replace("\\_", "_"),
                   hatch=["", "//", ".."][j], edgecolor="white")
        ax.set_xticks(x)
        ax.set_xticklabels([f"{c}\n{e * 100:.0f}%" for c, e in sets], fontsize=7)
        ax.set_title(ttl, fontsize=9)
    axs[0].legend(fontsize=7, loc="upper right")
    fig.tight_layout()
    fig.savefig(f"{FIG}/filter_removal.pdf")


def late(h, t0=55):
    v = [e["test_wga"] for e in h if e["t"] >= t0]
    return np.mean(v) if v else np.nan


def taskB():
    B = jl("results/taskB/aligned.jsonl")
    B["late"] = B.history.apply(late)
    B["upd"] = B.apply(lambda r: np.mean([r["updates_per_client"][k] for k in r["slow_clients"]]), axis=1)
    order = ["async+fedSPARE, slow=majority", "async+fedSPARE, slow=minority", "+1/rate scaling", "+group-weighted cache",
             "+fewer local steps (slow)", "+fewer local steps (slow), scaled", "+fewer local steps (slow), scaled + cache",
             "+random subset (slow)", "+strat. random (slow)", "+GC-FL coreset (slow)", "+EPIC subset (slow)",
             "+strat. random (slow), scaled", "+GC-FL coreset (slow), scaled", "+strat. random + cache", "+GC-FL coreset + cache"]
    rows = []
    for n in order:
        d = B[B.name == n]
        if d.empty:
            continue
        rows.append([n.replace("async+fedSPARE, ", "").replace("slow=majority", "control: majority clients slow")
                     .replace("slow=minority", "no fix: minority clients slow").replace("+", "+\\,"),
                     str(len(d)), pm(d.test_wga), pm(d.late), f"{d.upd.mean():.0f}", f"{d.rho_eff_weighted.mean():.3f}"])
    tex_table("tab_taskB", ["Slow-client / server policy", "seeds", "WGA best val.", "WGA, $t\\geq55$", "updates (slow)",
                            "$\\rho_{\\text{eff}}^{w}$"], rows, "lccccc")

    T = jl("results/taskB/fedspare_timing.jsonl")
    T["rec"] = T.spare_info.apply(lambda d: d.get("minority_recall"))
    rows = []
    for t in (1, 2, 3, 5, 8, 12, 20):
        r = [str(t)]
        for pre in ("inference", "inference fast-slow"):
            for f in ("snapshot", "trajectory"):
                r.append(pm(T[T.name == f"{pre} {f} t={t}"].rec, scale=100))
        rows.append(r)
    tex_table("tab_fedspare", ["$t$", "snap.", "traj.", "snap.", "traj."], rows, "lcccc",
              groups="& \\multicolumn{2}{c}{minority clients slow} & \\multicolumn{2}{c}{majority clients slow} \\\\")


def e3():
    X = jl("results/ext/prune.jsonl")
    rows = []
    for base in ("erm", "spare"):
        for sp in (0.8, 0.9, 0.95):
            for sc, sl in (("magnitude", "magnitude"), ("snip_random", "SNIP, random batch"), ("snip_balanced", "SNIP, balanced batch")):
                d = X[(X.base == base) & (X.sparsity == sp) & (X.score == sc)]
                r = [base.upper(), f"{sp * 100:.0f}\\%", sl]
                for ft in ("none", "full", "full_spare", "rand5", "strat5"):
                    r.append(pm(d[d.ft == ft].test_wga))
                rows.append(r)
        rows.append("\\midrule")
    tex_table("tab_e3", ["Base", "Sparsity", "Score", "no FT", "full", "full + SPARE", "random 5\\%", "quota 5\\%"],
              rows[:-1], "lllccccc")


def main_table():
    """Main-text Table 1: best-validation and final-checkpoint WGA, rho 0.99 / 5% and rho 0.95 / 2%."""
    A = pd.concat([jl("results/taskA/train.jsonl")] + [jl(f"results/taskA/train_ctrl_s{s}.jsonl") for s in range(3)])
    A = A[(A.warmup == 1) & (A.protocol == "equal_step")]
    Cr = jl("results/central_refs.jsonl")
    Cr = Cr[Cr.warmup == 1]
    Ce = jl("results/central_refs.jsonl")
    def cell(d):
        return (pm(d.test_wga), pm(d.final_test_wga)) if len(d) else ("--", "--")
    def ref(m, corr):
        d = Ce[(Ce["corr"] == corr) & (Ce.method == m)]
        d = d[d.warmup == (1 if (m == "spare" or corr == 0.99) else 2)]
        return d
    rows = []
    for lab, m, dag in [("ERM, full data", "erm", ""), ("SPARE, full data", "spare", "")]:
        r = [lab, "1\\%" if m == "erm" else "80\\%"]
        for corr in (0.99, 0.95):
            r += list(cell(ref(m, corr)))
        rows.append(r)
    spec = [("Random (unweighted)$^\\dagger$", "random"), ("CRAIG (unweighted)$^\\dagger$", "craig_unweighted"),
            ("EPIC", "epic"), ("EPIC + SPARE", "epic+spare"), ("Random + SPARE", "random+spare"), ("CRAIG + SPARE", "craig+spare"),
            "\\midrule", ("Quota, random picks (stratified)", "strat_random_equal"),
            ("\\quad uniform weights (quota only)", "strat_random_equal_unw"), ("Quota, facility location (GC-FL)", "gcfl_equal"),
            ("\\quad cell-uniform weights", "gcfl_equal_cellunif"), ("\\quad true groups (oracle)", "oracle_gcfl")]
    D = jl("results/taskA/diagnostics.jsonl")
    D = D[(D.tag == "final_w1") & (D["corr"] == 0.99) & (D.budget == 0.05)]
    for it in spec:
        if isinstance(it, str):
            rows.append(it)
            continue
        lab, m = it
        mass = A[(A["corr"] == 0.99) & (A.budget == 0.05) & (A.method == m)].minority_mass_weights
        r = [lab, f"{100 * mass.mean():.0f}\\%" if len(mass) else "--"]
        for corr, b in ((0.99, 0.05), (0.95, 0.02)):
            r += list(cell(A[(A["corr"] == corr) & (A.budget == b) & (A.method == m)]))
        rows.append(r)
    tex_table("tab_main", ["Method", "mass", "best val.", "final", "best val.", "final"], rows, "lccccc",
              groups="& ($\\rho$=.99) & \\multicolumn{2}{c}{WGA, $\\rho=0.99$, 5\\%} & \\multicolumn{2}{c}{WGA, $\\rho=0.95$, 2\\%} \\\\")


if __name__ == "__main__":
    taskA()
    main_table()
    e1()
    e2()
    taskB()
    e3()
    write_macros()
    print("ok")
