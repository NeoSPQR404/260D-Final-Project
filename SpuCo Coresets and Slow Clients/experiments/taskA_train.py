"""Task A training: select a weighted subset from the warm-up context, train a fresh LeNet on it.

Protocols:
  equal_step  (default): epochs = round(E_full / budget) so every run takes the same number of SGD steps
                         as E_full full-data epochs (isolates data quality); eval every ~1/budget epochs.
  equal_epoch:           E_full epochs on the subset (coreset speed/accuracy trade-off).
Weights are used as sampling probabilities (with replacement), as in SPARE.
"""
import argparse

import numpy as np
import torch

from common import load_D, warmup_context, train_model, append_jsonl, done_keys, ROOT
from selection.methods import METHODS

p = argparse.ArgumentParser()
p.add_argument("--corr", type=float, default=0.99)
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--budgets", type=float, nargs="+", default=[0.05, 0.1])
p.add_argument("--methods", nargs="+", default=["random+spare", "craig+spare", "epic", "strat_random_equal", "gcfl_equal"])
p.add_argument("--protocol", choices=["equal_step", "equal_epoch"], default="equal_step")
p.add_argument("--epochs", type=int, default=20, help="full-data epoch equivalent")
p.add_argument("--warmup", type=int, default=1)
p.add_argument("--feature", default="grad")
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--out", default=f"{ROOT}/results/taskA/train.jsonl")
a = p.parse_args()

D = load_D(a.corr)
print("device:", D["train"]["Xf"].device, flush=True)
keys = ["method", "budget", "seed", "corr", "protocol", "warmup", "feature"]
done = done_keys(a.out, keys)
for seed in a.seeds:
    ctx = warmup_context(D, a.corr, seed, a.warmup, feature=a.feature)
    for b in a.budgets:
        for m in a.methods:
            if (m, b, seed, a.corr, a.protocol, a.warmup, a.feature) in done:
                continue
            o = METHODS[m](ctx, b, seed)
            idx = torch.as_tensor(o["idx"])
            w = torch.as_tensor(o["weights"], dtype=torch.float)
            if a.protocol == "equal_step":
                ep, ev = int(round(a.epochs / b)), max(1, int(round(1 / b)))
            else:
                ep, ev = a.epochs, 1
            _, r = train_model(D, idx=idx.to(D["train"]["Xf"].device), weights=w, epochs=ep, lr=a.lr, seed=seed,
                               eval_every=ev)
            mi = ctx["minority"][o["idx"]]
            row = {"method": m, "budget": b, "seed": seed, "corr": a.corr, "protocol": a.protocol,
                   "warmup": a.warmup, "feature": a.feature, "epochs_run": ep,
                   "n_minority_sel": int(mi.sum()),
                   "minority_mass_weights": float(o["weights"][mi].sum() / o["weights"].sum()),
                   **r}
            append_jsonl(a.out, row)
            print(f"{m:20s} b={b} seed={seed}: WGA {r['test_wga']:.1f} avg {r['test_avg_acc']:.1f} "
                  f"min {r['test_min_acc']:.1f} (#min sel {int(mi.sum())}, best ep {r['best_epoch']}/{ep}, "
                  f"{r['train_time_s']:.0f}s)", flush=True)
