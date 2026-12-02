"""E1/E2 diagnostics: quality of label-free group inference from a snapshot vs a training trajectory.

For each (corr, label-noise eta, seed, proxy arch) we record a 5-epoch ERM trajectory (4 checkpoints per
epoch) and run SPARE-style per-class k-means on several feature specs. Output: results/ext/purity.jsonl.
"""
import argparse
import time

import numpy as np

from ext_common import load_D_noise, record_trajectory, grouping, purity_stats, append_jsonl, done_keys, ROOT

SPECS = ["snap@0.25", "snap@0.5", "snap@1", "snap@2", "snap@3", "snap@5",
         "traj@0-1", "traj@0-2", "traj@0-5", "traj@1-5", "loss@0-5"]

p = argparse.ArgumentParser()
p.add_argument("--corr", type=float, default=0.95)
p.add_argument("--eta", type=float, default=0.0)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--archs", nargs="+", default=["lenet", "tiny"])
p.add_argument("--specs", nargs="+", default=SPECS)
p.add_argument("--out", default=f"{ROOT}/results/ext/purity.jsonl")
a = p.parse_args()

D = load_D_noise(a.corr, a.eta)
tr = D["train"]
y = tr["y"].cpu().numpy()
s = tr["s"].cpu().numpy()
noisy = tr["noisy"].numpy()
minority_true = (s != tr["y_clean"].cpu().numpy()) & ~noisy
keys = ["corr", "eta", "seed", "arch", "spec"]
done = done_keys(a.out, keys)
for seed in a.seeds:
    for arch in a.archs:
        traj = record_trajectory(D, a.corr, seed, a.eta, arch)
        for spec in a.specs:
            if (a.corr, a.eta, seed, arch, spec) in done:
                continue
            t0 = time.time()
            cl = grouping(traj, y, spec, seed=seed)
            st = purity_stats(cl["cluster"].numpy(), y, s, minority_true, noisy if a.eta > 0 else None)
            row = {"corr": a.corr, "eta": a.eta, "seed": seed, "arch": arch, "spec": spec,
                   "k": cl["k"], "sil": [round(v, 4) for v in cl["sil"]], **st,
                   "cluster_time_s": time.time() - t0, "traj_time_s": traj["time_s"],
                   "traj_train_time_s": traj["train_time_s"], "n_params": traj["n_params"]}
            append_jsonl(a.out, row)
            print(f"c{a.corr} n{a.eta} s{seed} {arch:5s} {spec:10s} k={cl['k']} purity {st['purity']:.3f} "
                  f"min-recall {st['minority_recall']:.3f}"
                  + (f" noise-in-min {st.get('noisy_in_minority_clusters', 0):.3f}" if a.eta > 0 else ""), flush=True)
