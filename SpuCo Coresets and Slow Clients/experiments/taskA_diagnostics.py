"""Task A selection diagnostics (no training beyond the warm-up model).

Outputs (results/taskA/):
  diagnostics.jsonl : per (seed, budget, method): minority kept, weighted minority mass, per-group counts, ...
  epic_filter.jsonl : EPIC isolation filter on full data: #dropped and minority share of dropped
  purity.jsonl      : purity of SPARE-inferred clusters vs true groups
"""
import argparse
import time

import numpy as np

from common import load_D, warmup_context, append_jsonl, ROOT
from selection.methods import METHODS, epic_filter
from spare import cluster_purity
import torch

p = argparse.ArgumentParser()
p.add_argument("--corr", type=float, default=0.95)
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--budgets", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.3])
p.add_argument("--methods", nargs="+", default=list(METHODS.keys()))
p.add_argument("--warmup", type=int, default=2)
p.add_argument("--feature", default="grad")
p.add_argument("--tag", default="main")
p.add_argument("--outdir", default=f"{ROOT}/results/taskA")
a = p.parse_args()

D = load_D(a.corr)
print("device:", D["train"]["Xf"].device, flush=True)
for seed in a.seeds:
    ctx = warmup_context(D, a.corr, seed, a.warmup, feature=a.feature)
    minority = ctx["minority"]
    g = ctx["g"]
    N, M = len(g), minority.sum()
    base = {"corr": a.corr, "seed": seed, "warmup": a.warmup, "feature": a.feature, "tag": a.tag}

    # ---- purity of inferred clusters
    pur, tab = cluster_purity(torch.as_tensor(ctx["cluster"]), torch.as_tensor(g))
    tab = tab.numpy()
    maj_group = tab.argmax(1)
    min_cluster = np.array([(mg // 5) != (mg % 5) for mg in maj_group])  # cluster dominated by a minority group
    min_in_min_cluster = minority & min_cluster[ctx["cluster"]]
    append_jsonl(f"{a.outdir}/purity.jsonl", {**base, "purity": pur, "k_per_class": ctx["k"], "sil": ctx["sil"],
                                              "n_clusters": int(len(tab)),
                                              "minority_recall": float(min_in_min_cluster.sum() / M),
                                              "cluster_sizes": tab.sum(1).astype(int).tolist(),
                                              "cluster_minority_frac": (tab[:, [i for i in range(25) if i // 5 != i % 5]].sum(1) / tab.sum(1)).round(4).tolist()})
    print(f"[purity] seed {seed}: purity {pur:.3f}, minority recall {min_in_min_cluster.sum() / M:.3f}, k={ctx['k']}",
          flush=True)

    # ---- EPIC filter on full data
    for frac in a.budgets:
        dr = epic_filter(ctx, frac, seed)
        append_jsonl(f"{a.outdir}/epic_filter.jsonl", {**base, "medoid_frac": frac, "n_dropped": int(len(dr)),
                                                       "frac_data_dropped": len(dr) / N,
                                                       "minority_share_of_dropped": float(minority[dr].mean()) if len(dr) else None,
                                                       "frac_minority_dropped": float(minority[dr].sum() / M),
                                                       "minority_base_rate": float(M / N)})
        print(f"[epic filter] medoid frac {frac}: dropped {len(dr)} ({len(dr) / N:.3%}); minority share of dropped "
              f"{minority[dr].mean() if len(dr) else float('nan'):.3f} vs base {M / N:.3f}", flush=True)

    # ---- selection diagnostics
    for frac in a.budgets:
        for m in a.methods:
            t0 = time.time()
            o = METHODS[m](ctx, frac, seed)
            dt = time.time() - t0
            idx, gm, w = o["idx"], o["gamma"], o["weights"]
            mi = minority[idx]
            cnt = np.bincount(g[idx], minlength=25)
            min_groups = [i for i in range(25) if i // 5 != i % 5]
            row = {**base, "method": m, "budget": frac, "n_sel": int(len(idx)), "select_time_s": dt,
                   "minority_kept_frac": float(mi.sum() / M),  # compare with budget
                   "minority_share_sel": float(mi.mean()),  # compare with base rate
                   "minority_mass_gamma": float(gm[mi].sum() / gm.sum()),
                   "minority_mass_weights": float(w[mi].sum() / w.sum()),
                   "minority_base_rate": float(M / N),
                   "min_group_count": int(cnt[min_groups].min()),
                   "empty_groups": int((cnt == 0).sum()),
                   "group_counts": cnt.tolist(),
                   "group_mass_weights": np.bincount(g[idx], weights=w / w.sum(), minlength=25).round(5).tolist()}
            if "rank" in o:  # greedy order information (CRAIG)
                r = o["rank"]
                row["mean_rank_minority"] = float(r[mi].mean()) if mi.any() else None
                row["mean_rank_majority"] = float(r[~mi].mean())
                row["mean_gamma_minority"] = float(gm[mi].mean()) if mi.any() else None
                row["mean_gamma_majority"] = float(gm[~mi].mean())
                row["frac_minority_singletons"] = float((gm[mi] <= 1).mean()) if mi.any() else None
            if "dropped" in o:
                dr = o["dropped"]
                row["n_dropped"] = int(len(dr))
                row["minority_share_of_dropped"] = float(minority[dr].mean()) if len(dr) else None
            append_jsonl(f"{a.outdir}/diagnostics.jsonl", row)
            print(f"[diag] b={frac:.2f} {m:18s} kept {row['minority_kept_frac']:.3f} share {row['minority_share_sel']:.3f} "
                  f"mass(g) {row['minority_mass_gamma']:.3f} mass(w) {row['minority_mass_weights']:.3f} "
                  f"empty {row['empty_groups']} ({dt:.1f}s)", flush=True)
