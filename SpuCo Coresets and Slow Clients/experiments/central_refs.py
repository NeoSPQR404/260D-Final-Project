"""Central full-data references: ERM and SPARE (and oracle group-balanced upsampling).

SPARE protocol: warm-up ERM for `--warmup` epochs on all data, per-class k-means on the softmax
outputs (silhouette-selected k), then train a fresh model with sampling weights 1/|cluster|^p.
Rows appended to results/central_refs.jsonl.
"""
import argparse

import numpy as np
import torch

from common import load_D, warmup_context, train_model, append_jsonl, done_keys, ROOT

p = argparse.ArgumentParser()
p.add_argument("--corr", type=float, default=0.95)
p.add_argument("--seeds", type=int, nargs="+", default=[0])
p.add_argument("--methods", nargs="+", default=["erm", "spare", "oracle_gb"])
p.add_argument("--epochs", type=int, default=20)
p.add_argument("--warmup", type=int, default=2)
p.add_argument("--lr", type=float, default=0.01)
p.add_argument("--out", default=f"{ROOT}/results/central_refs.jsonl")
a = p.parse_args()

D = load_D(a.corr)
print("device:", D["train"]["Xf"].device, flush=True)
done = done_keys(a.out, ["method", "corr", "seed", "epochs", "warmup"])
for seed in a.seeds:
    for m in a.methods:
        if (m, a.corr, seed, a.epochs, a.warmup) in done:
            continue
        w = None
        extra = {}
        if m == "spare":
            ctx = warmup_context(D, a.corr, seed, a.warmup)
            cl = torch.as_tensor(ctx["cluster"])
            w = 1.0 / torch.bincount(cl).float()[cl] ** torch.as_tensor(ctx["power"])
            extra = {"k": ctx["k"], "sil": ctx["sil"]}
        elif m == "oracle_gb":  # group-balanced upsampling with TRUE groups (upper-bound style ref)
            g = D["train"]["g"].cpu()
            w = 1.0 / torch.bincount(g, minlength=25).float()[g]
        _, r = train_model(D, weights=w, epochs=a.epochs, lr=a.lr, seed=seed)
        row = {"method": m, "corr": a.corr, "seed": seed, "epochs": a.epochs, "warmup": a.warmup, **extra,
               **{k: v for k, v in r.items()}}
        append_jsonl(a.out, row)
        print(f"{m} corr={a.corr} seed={seed}: test WGA {r['test_wga']:.1f} avg {r['test_avg_acc']:.1f} "
              f"min {r['test_min_acc']:.1f} (best ep {r['best_epoch']})", flush=True)
