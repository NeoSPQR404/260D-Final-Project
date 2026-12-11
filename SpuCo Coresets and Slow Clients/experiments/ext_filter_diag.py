"""Noise-filter diagnostics without training (final report): for each (corr, eta, seed), how much of the label
noise and of the true (clean) minority each label-free filter removes, and, for the SPARE-debiased model, the
disagreement rule evaluated after each of its 3 epochs (early-learning vs memorisation).
Output: results/ext/filter_diag.jsonl"""
import argparse

import numpy as np

from ext_common import (load_D_noise, record_trajectory, build_ctx, noise_filter, debiased_loss,
                        minority_cluster_mask, append_jsonl, done_keys, ROOT)

p = argparse.ArgumentParser()
p.add_argument("--settings", nargs="+", default=["0.95:0.0", "0.95:0.02", "0.95:0.05", "0.95:0.10", "0.97:0.03",
                                                  "0.99:0.0", "0.99:0.01"])
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--grouping", default="snap@1|p1")
p.add_argument("--out", default=f"{ROOT}/results/ext/filter_diag.jsonl")
a = p.parse_args()
done = done_keys(a.out, ["corr", "eta", "seed", "filter"])
for st in a.settings:
    corr, eta = map(float, st.split(":"))
    D = load_D_noise(corr, eta)
    for seed in a.seeds:
        traj = record_trajectory(D, corr, seed, eta, "lenet", verbose=False)
        ctx = build_ctx(D, traj, a.grouping, seed)
        nf, mt = ctx["noisy"], ctx["minority"]
        M = minority_cluster_mask(ctx)
        rows = []
        for f in ["traj_persist", "spare_disagree", "gmm_erm"]:
            keep, _ = noise_filter(f, D, ctx, traj, corr, seed, eta, a.grouping)
            rows.append((f, ~keep))
        dl = debiased_loss(D, ctx, corr, seed, eta, a.grouping)
        for e in range(dl["pred"].shape[0]):
            rows.append((f"disagree_epoch{e + 1}", M & (dl["pred"][e] != ctx["y"])))
        for f, rm in rows:
            if (corr, eta, seed, f) in done:
                continue
            row = {"corr": corr, "eta": eta, "seed": seed, "filter": f, "grouping": a.grouping,
                   "n_removed": int(rm.sum()), "n_noisy": int(nf.sum()), "n_minority": int(mt.sum()),
                   "noise_removed_frac": float(rm[nf].mean()) if nf.any() else None,
                   "minority_removed_frac": float(rm[mt].mean()),
                   "precision": float(nf[rm].mean()) if rm.any() else None,
                   "noise_share_of_minority_clusters": float(nf[M].mean())}
            append_jsonl(a.out, row)
            print(row, flush=True)
