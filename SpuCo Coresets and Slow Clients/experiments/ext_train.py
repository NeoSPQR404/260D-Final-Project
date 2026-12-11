"""Training runs for the extensions (E1 trajectory grouping, E2 label noise + filters).

Pipeline per row: record proxy trajectory -> group inference (`--grouping` spec on `--arch` trajectory)
-> optional noise filter (removes examples from the ground set) -> selection method at budget
(budget 1.0 = full data: methods full_erm / full_spare) -> train a fresh LeNet with the equal-step protocol
(SGD steps of 20 full-data epochs), test metrics at best validation WGA. Output: results/ext/train.jsonl
"""
import argparse
import time

import numpy as np
import torch

from ext_common import (load_D_noise, record_trajectory, build_ctx, subset_ctx, noise_filter, append_jsonl,
                        done_keys, ROOT)
from selection.methods import METHODS, spare_factor
from train import train_model

p = argparse.ArgumentParser()
p.add_argument("--corr", type=float, default=0.95)
p.add_argument("--eta", type=float, default=0.0)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--budgets", type=float, nargs="+", default=[0.05])
p.add_argument("--methods", nargs="+", default=["strat_random_equal", "gcfl_equal"])
p.add_argument("--grouping", default="snap@1")
p.add_argument("--arch", default="lenet", help="proxy whose trajectory is used for grouping/features")
p.add_argument("--filters", nargs="+", default=["none"])
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--noise_seed", type=int, default=0, help="label-noise draw (0 = the draw used for all original rows)")
p.add_argument("--tag", default="")
p.add_argument("--out", default=f"{ROOT}/results/ext/train.jsonl")
a = p.parse_args()

D = load_D_noise(a.corr, a.eta, a.noise_seed)
dev = D["train"]["Xf"].device
keys = ["corr", "eta", "seed", "budget", "method", "grouping", "arch", "filter", "noise_seed"]
done = {k[:-1] + (k[-1] or 0,) for k in done_keys(a.out, keys)}  # old rows have no noise_seed -> 0
for seed in a.seeds:
    traj = record_trajectory(D, a.corr, seed, a.eta, a.arch, noise_seed=a.noise_seed)
    t0 = time.time()
    feat_time = 1.0
    ctx_full = build_ctx(D, traj, a.grouping, seed, feat_time=feat_time)
    group_time = time.time() - t0
    for filt in a.filters:
        keep, finfo = noise_filter(filt, D, ctx_full, traj, a.corr, seed, a.eta, a.grouping, noise_seed=a.noise_seed)
        ctx, kidx = subset_ctx(ctx_full, keep)
        nf = ctx_full["noisy"]
        mt = ctx_full["minority"]
        fstats = {"n_removed": int((~keep).sum()),
                  "noise_removed_frac": float((~keep)[nf].mean()) if nf.any() else None,
                  "minority_removed_frac": float((~keep)[mt].mean()),
                  "removed_noise_precision": float(nf[~keep].mean()) if (~keep).any() else None}
        for b in a.budgets:
            for m in a.methods:
                if (a.corr, a.eta, seed, b, m, a.grouping, a.arch, filt, a.noise_seed) in done:
                    continue
                if b >= 1.0:
                    idx = np.arange(len(ctx["y"]))
                    if m == "full_erm":
                        w = None
                    elif m == "full_spare":
                        w = spare_factor(ctx, idx)
                    else:
                        raise ValueError(m)
                else:
                    o = METHODS[m](ctx, b, seed)
                    idx, w = o["idx"], o["weights"]
                gidx = kidx[idx]
                ep, ev = int(round(a.epochs / b)), max(1, int(round(1 / b)))
                _, r = train_model(D, idx=torch.as_tensor(gidx).to(dev),
                                   weights=None if w is None else torch.as_tensor(w, dtype=torch.float),
                                   epochs=ep, lr=a.lr, seed=seed, eval_every=ev)
                mi = ctx_full["minority"][gidx]
                ni = ctx_full["noisy"][gidx]
                wn = np.ones(len(gidx)) if w is None else np.asarray(w, float)
                r.pop("history", None)
                row = {"corr": a.corr, "eta": a.eta, "seed": seed, "budget": b, "method": m,
                       "grouping": a.grouping, "arch": a.arch, "filter": filt, "noise_seed": a.noise_seed, "tag": a.tag,
                       "device": str(dev), "epochs_run": ep,
                       "k": ctx_full["k"], "group_time_s": group_time, "traj_train_time_s": traj["train_time_s"],
                       "n_sel": int(len(gidx)), "n_minority_sel": int(mi.sum()), "n_noisy_sel": int(ni.sum()),
                       "minority_mass": float(wn[mi].sum() / wn.sum()), "noise_mass": float(wn[ni].sum() / wn.sum()),
                       **fstats, **finfo, **r}
                append_jsonl(a.out, row)
                print(f"c{a.corr} n{a.eta} s{seed} {a.grouping}/{a.arch} {filt:9s} {m:18s} b={b}: WGA {r['test_wga']:.1f} "
                      f"avg {r['test_avg_acc']:.1f} | #min {int(mi.sum())} #noisy {int(ni.sum())} "
                      f"noise-mass {row['noise_mass']:.3f} ({r['train_time_s']:.0f}s)", flush=True)
