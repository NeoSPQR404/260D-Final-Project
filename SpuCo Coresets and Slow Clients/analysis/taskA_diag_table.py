"""Summarise Task A selection diagnostics (mean ± std over seeds) straight from the JSONL files."""
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = f"{ROOT}/results/taskA"


def load(name):
    with open(f"{R}/{name}") as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


def ms(s, scale=100, nd=1):
    s = s.dropna() * scale
    if len(s) == 0:
        return "–"
    return f"{s.mean():.{nd}f}" + (f" ± {s.std():.{nd}f}" if len(s) > 1 else "")


def diag_table(tag="main", corr=0.95, methods=None):
    d = load("diagnostics.jsonl")
    d = d[(d.tag == tag) & (d["corr"] == corr)].drop_duplicates(["seed", "method", "budget"], keep="last")
    methods = methods or list(dict.fromkeys(d.method))
    rows = []
    for m in methods:
        for b in sorted(d.budget.unique()):
            x = d[(d.method == m) & (d.budget == b)]
            if len(x) == 0:
                continue
            rows.append({"method": m, "budget": b, "seeds": len(x),
                         "minority kept (%)": ms(x.minority_kept_frac),
                         "minority share of S (%)": ms(x.minority_share_sel),
                         "minority mass, CRAIG γ (%)": ms(x.minority_mass_gamma),
                         "minority mass, train weights (%)": ms(x.minority_mass_weights),
                         "empty groups (/25)": ms(x.empty_groups, 1, 1)})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "main"
    pd.set_option("display.width", 250, "display.max_rows", 500, "display.max_columns", 20)
    print(diag_table(tag).to_string(index=False))
    d = load("diagnostics.jsonl")
    c = d[(d.tag == tag) & (d.method == "craig")]
    print("\nCRAIG greedy order / weights (mean over seeds):")
    print(c.groupby("budget")[["mean_rank_minority", "mean_rank_majority", "mean_gamma_minority",
                               "mean_gamma_majority", "frac_minority_singletons"]].mean().round(3).to_string())
    e = load("epic_filter.jsonl")
    e = e[e.tag == tag]
    print("\nEPIC filter on full data:")
    print(e.groupby("medoid_frac")[["n_dropped", "frac_data_dropped", "minority_share_of_dropped",
                                    "frac_minority_dropped", "minority_base_rate"]].agg(["mean", "std"]).round(3).to_string())
    p = load("purity.jsonl")
    print("\nSPARE cluster purity:")
    print(p[["tag", "seed", "purity", "minority_recall", "k_per_class", "sil"]].to_string(index=False))
