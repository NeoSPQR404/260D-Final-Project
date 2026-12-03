"""Build every report table (Markdown) directly from the results files. Numbers are never typed by hand.

Writes reports/tables/*.md.  Usage: python analysis/make_tables.py
"""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = f"{ROOT}/reports/tables"


def jl(path):
    path = f"{ROOT}/{path}"
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path) as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


def ms(x, nd=1, scale=1.0):
    x = np.asarray([v for v in x if v is not None and v == v], float) * scale
    if len(x) == 0:
        return "–"
    s = f"{x.mean():.{nd}f}"
    if len(x) > 1:
        s += f" ± {x.std(ddof=1):.{nd}f}"
    return s


def md(df):
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join(["---"] * len(cols)) + "|"]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def write(name, text):
    os.makedirs(OUT, exist_ok=True)
    with open(f"{OUT}/{name}.md", "w") as fh:
        fh.write(text)
    print(f"== {name}\n{text}")


# ---------------------------------------------------------------- central references
def refs_table():
    R = jl("results/central_refs.jsonl")
    rows = []
    for (c, m, w), x in R.groupby(["corr", "method", "warmup"]):
        if m == "erm" and w != 2 and ((R["corr"] == c) & (R.method == "erm") & (R.warmup == 2)).any():
            continue  # ERM does not depend on the warm-up; keep one copy
        rows.append({"corr": c, "method": {"erm": "ERM", "spare": "SPARE", "oracle_gb": "Oracle group-balanced"}[m],
                     "warm-up (SPARE)": w if m == "spare" else "–", "seeds": len(x),
                     "WGA (%)": ms(x.test_wga), "Minority acc. (%)": ms(x.test_min_acc),
                     "Avg acc. (%)": ms(x.test_avg_acc)})
    write("central_refs", md(pd.DataFrame(rows)))


# ---------------------------------------------------------------- Task A
NAMES_A = {"random": "Random", "random+spare": "Random + SPARE", "craig": "CRAIG",
           "craig_unweighted": "CRAIG (unweighted)", "craig+spare": "CRAIG + SPARE", "epic": "EPIC",
           "epic+spare": "EPIC + SPARE", "el2n_hard": "EL2N-hard", "el2n_easy": "EL2N-easy",
           "gcfl_prop": "GC-FL (prop.)", "gcfl_equal": "GC-FL (equal) [ours]", "gcfl_sqrt": "GC-FL (sqrt)",
           "strat_random_prop": "Strat. random (prop.)", "strat_random_equal": "Strat. random (equal)",
           "strat_random_sqrt": "Strat. random (sqrt)", "gcfl_equal_noup": "GC-FL (equal), no SPARE wt.",
           "oracle_gcfl": "Oracle GC-FL (true groups)"}


def taskA_diag():
    d = jl("results/taskA/diagnostics.jsonl")
    d = d[(d.tag == "main")].drop_duplicates(["seed", "method", "budget"], keep="last")
    order = ["random", "craig", "craig_unweighted", "epic", "el2n_hard", "el2n_easy", "random+spare", "craig+spare",
             "strat_random_equal", "gcfl_equal", "oracle_gcfl"]
    rows = []
    for m in order:
        for b in [0.05, 0.1]:
            x = d[(d.method == m) & (d.budget == b)]
            if len(x) == 0:
                continue
            rows.append({"Method": NAMES_A[m], "Budget": f"{int(b * 100)}%", "seeds": len(x),
                         "Minority kept (%)": ms(x.minority_kept_frac, scale=100),
                         "Minority share of subset (%)": ms(x.minority_share_sel, scale=100),
                         "Minority mass, CRAIG weights (%)": ms(x.minority_mass_gamma, scale=100),
                         "Minority mass, training weights (%)": ms(x.minority_mass_weights, scale=100),
                         "Empty groups (/25)": ms(x.empty_groups)})
    base = d.minority_base_rate.iloc[0] * 100
    write("taskA_diagnostics", f"Corr 0.95, 2-epoch warm-up, gradient features; minority base rate {base:.1f}%.\n\n"
          + md(pd.DataFrame(rows)))

    e = jl("results/taskA/epic_filter.jsonl")
    e = e[e.tag == "main"]
    rows = []
    for f, x in e.groupby("medoid_frac"):
        rows.append({"Medoids per class": f"{int(f * 100)}%", "seeds": len(x),
                     "Data dropped (%)": ms(x.frac_data_dropped, scale=100),
                     "Minority share of dropped (%)": ms(x.minority_share_of_dropped, scale=100),
                     "Minority examples removed (%)": ms(x.frac_minority_dropped, scale=100)})
    write("taskA_epic_filter", md(pd.DataFrame(rows)))

    c = d[d.method == "craig"]
    rows = []
    for b, x in c.groupby("budget"):
        rows.append({"Budget": f"{int(b * 100)}%", "Greedy rank, minority": ms(x.mean_rank_minority, 2),
                     "Greedy rank, majority": ms(x.mean_rank_majority, 2),
                     "Mean weight γ, minority": ms(x.mean_gamma_minority, 1),
                     "Mean weight γ, majority": ms(x.mean_gamma_majority, 1),
                     "Minority medoids that are singletons (%)": ms(x.frac_minority_singletons, scale=100)})
    write("taskA_craig_order", "Normalised greedy rank: 0 = picked first, 1 = picked last.\n\n" + md(pd.DataFrame(rows)))

    # diagnostics at the 1-epoch warm-up used by the training runs
    d1 = jl("results/taskA/diagnostics.jsonl")
    d1 = d1[d1.tag == "warmup1"].drop_duplicates(["seed", "method", "budget"], keep="last")
    rows = []
    for m in ["random+spare", "craig+spare", "epic", "strat_random_equal", "gcfl_equal", "oracle_gcfl"]:
        for b in [0.05, 0.1]:
            x = d1[(d1.method == m) & (d1.budget == b)]
            if len(x) == 0:
                continue
            rows.append({"Method": NAMES_A[m], "Budget": f"{int(b * 100)}%", "seeds": len(x),
                         "Minority kept (%)": ms(x.minority_kept_frac, scale=100),
                         "Minority mass, training weights (%)": ms(x.minority_mass_weights, scale=100),
                         "Empty groups (/25)": ms(x.empty_groups)})
    if rows:
        write("taskA_diagnostics_w1", "Corr 0.95, 1-epoch warm-up (the setting used for the training runs).\n\n"
              + md(pd.DataFrame(rows)))

    p = jl("results/taskA/purity.jsonl")
    rows = []
    for t, x in p.groupby("tag", sort=False):
        x = x.drop_duplicates("seed", keep="last")
        rows.append({"setting": t, "seeds": len(x), "purity (%)": ms(x.purity, scale=100),
                     "minority recall (%)": ms(x.minority_recall, scale=100),
                     "k per class": "; ".join(str(k) for k in x.k_per_class)})
    write("taskA_purity", md(pd.DataFrame(rows)))


def taskA_train():
    A = jl("results/taskA/train.jsonl")
    R = jl("results/central_refs.jsonl")
    for corr in sorted(A["corr"].unique()):
        x0 = A[(A["corr"] == corr) & (A.protocol == "equal_step") & (A.warmup == 1)]  # 5-epoch rows are the impure-cluster ablation
        rows = []
        for ref, lab in [("erm", "ERM (full data)"), ("spare", "SPARE (full data)")]:
            r = R[(R["corr"] == corr) & (R.method == ref)]
            if ref == "spare":
                r = r[r.warmup == 1]
            if len(r):
                rows.append({"Method": lab, "Budget": "100%", "seeds": len(r), "WGA (%)": ms(r.test_wga),
                             "Minority acc. (%)": ms(r.test_min_acc), "Avg acc. (%)": ms(r.test_avg_acc),
                             "Final-epoch WGA (%)": ms(r.final_test_wga), "# minority examples kept": "all"})
        for b in sorted(x0.budget.unique()):
            for m in ["random+spare", "craig+spare", "epic", "epic+spare", "strat_random_equal", "gcfl_equal",
                      "oracle_gcfl"]:
                x = x0[(x0.method == m) & (x0.budget == b)]
                if len(x) == 0:
                    continue
                rows.append({"Method": NAMES_A[m], "Budget": f"{int(b * 100)}%", "seeds": len(x),
                             "WGA (%)": ms(x.test_wga), "Minority acc. (%)": ms(x.test_min_acc),
                             "Avg acc. (%)": ms(x.test_avg_acc), "Final-epoch WGA (%)": ms(x.final_test_wga),
                             "# minority examples kept": ms(x.n_minority_sel, 0)})
        write(f"taskA_train_c{corr}", f"Corr {corr}; equal-step protocol (every run takes the SGD steps of 20 "
              f"full-data epochs); 1-epoch warm-up; test metrics at the best-validation-WGA checkpoint (ties go to the "
              f"earliest checkpoint); final-epoch WGA uses no model selection.\n\n"
              + md(pd.DataFrame(rows)))


# ---------------------------------------------------------------- Task B
def late_wga(hist, t0=55):
    """Mean test WGA over the second half of the horizon (no model selection): robust to the oscillation that a
    best-of-20 validation checkpoint hides."""
    return float(np.mean([h["test_wga"] for h in hist if h["t"] >= t0 - 1e-9]))


def first_t(hist, thr=80):
    t = next((h["t"] for h in hist if h["test_wga"] >= thr), None)
    return "–" if t is None else f"{t:.0f}"


def taskB(out="aligned"):
    B = jl(f"results/taskB/{out}.jsonl")
    if len(B) == 0:
        return
    order = ["async+fedSPARE, slow=majority", "async+fedSPARE, slow=minority", "+1/rate scaling",
             "+group-weighted cache", "+random subset (slow)", "+EPIC subset (slow)", "+GC-FL coreset (slow)",
             "+strat. random (slow)", "+fewer local steps (slow)", "+GC-FL coreset (slow), scaled",
             "+strat. random (slow), scaled", "+fewer local steps (slow), scaled", "+GC-FL coreset + cache",
             "+strat. random + cache"]
    names = [n for n in order if n in set(B.name)] + [n for n in dict.fromkeys(B.name) if n not in order]
    rows = []
    for n in names:
        x = B[B.name == n]
        slow = "majority" if (x.placement == "fast").all() else "minority"
        u = np.array(list(x.updates_per_client))
        sl = [int(round(np.mean([uu[k] for uu, sc in zip(x.updates_per_client, x.slow_clients) for k in sc])))]
        fa = int(round(np.mean([np.mean([uu[k] for k in range(len(uu)) if k not in sc])
                                for uu, sc in zip(x.updates_per_client, x.slow_clients)])))
        disp = {"async+fedSPARE, slow=majority": "Async + fed. SPARE", "async+fedSPARE, slow=minority": "Async + fed. SPARE"}
        r = {"Training": disp.get(n, n), "Slow clients": slow, "seeds": len(x), "WGA (%)": ms(x.test_wga),
             "Minority acc. (%)": ms(x.test_min_acc),
             "ρ_eff (raw)": f"{x.rho_eff_raw.mean():.3f}", "ρ_eff (weighted)": f"{x.rho_eff_weighted.mean():.3f}",
             "u_k slow / fast": f"{sl[0]} / {fa}",
             "Final test WGA (%)": ms([hh[-1]["test_wga"] for hh in x.history]),
             "Mean test WGA, t ≥ 55 (%)": ms([late_wga(hh) for hh in x.history]),
             "First t with test WGA ≥ 80": " / ".join(first_t(hh) for hh in x.history),
             "Selection time, total over slow clients (units)": f"{x.selection_time_units.mean():.1f}"}
        rows.append(r)
    write(f"taskB_{out}", "Our reimplementation (simulator v2, teammate protocol); corr 0.95; 10 clients; all "
          "minority data on clients 0–1; slow clients 5× slower; time unit = one fast local epoch; horizon 100; "
          "WGA / minority acc. at the best-validation-WGA checkpoint (ties go to the latest checkpoint); final and "
          "mean-over-t ≥ 55 test WGA use no model selection; first time test WGA ≥ 80 is given per seed (– = never).\n\n" + md(pd.DataFrame(rows)))
    if "grad_cos_update_dir" in B:
        g = B[B.grad_cos_update_dir.notna()]
        rows = []
        for n, x in g.groupby("name", sort=False):
            rows.append({"Slow-client policy": n, "seeds": len(x),
                         "cos(sample grad, full grad)": ms(x.grad_cos_sample_grad, 3),
                         "‖sample grad − full grad‖/‖full grad‖": ms(x.grad_relerr_sample_grad, 3),
                         "cos(update dir, full grad)": ms(x.grad_cos_update_dir, 3),
                         "‖unit update − unit full grad‖": ms(x.grad_dist_unit_update_dir, 3)})
        if rows:
            write(f"taskB_{out}_grad", "Gradient alignment on slow clients, averaged over their rounds. The full "
                  "gradient is the SPARE-weighted loss over all local data at the downloaded model.\n\n"
                  + md(pd.DataFrame(rows)))


def taskB_feasibility():
    B = jl("results/taskB/feasibility.jsonl")
    rows = []
    for n, x in B.groupby("name", sort=False):
        rows.append({"Training (simulator v1, corr 0.99, horizon 25)": n, "seeds": len(x), "WGA (%)": ms(x.test_wga),
                     "ρ_eff (raw)": f"{x.rho_eff_raw.mean():.4f}", "ρ_eff (weighted)": f"{x.rho_eff_weighted.mean():.4f}",
                     "u_k slow": str(sorted({tuple(u[:2]) for u in x.updates_per_client}))})
    write("taskB_feasibility_v1", md(pd.DataFrame(rows)))


if __name__ == "__main__":
    refs_table()
    taskA_diag()
    taskA_train()
    taskB_feasibility()
    taskB("aligned")
