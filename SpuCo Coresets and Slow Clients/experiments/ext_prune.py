"""E3: data selection for pruning (lecture 12 x lecture 11).

1. Dense LeNet trained for 20 epochs on full data with ERM or SPARE (FINAL weights are pruned; SPARE uses its
   default power rule, p = 2 below silhouette 0.9).
2. Global unstructured pruning of conv/linear weights at sparsity s by
     magnitude |theta|                         (data-free)
     snip_random   |theta * dL/dtheta| on a random 1024-example calibration batch
     snip_balanced same, calibration batch stratified equally over SPARE-inferred clusters (label-free)
3. Fine-tuning with the mask fixed, equal SGD steps (--ft_epochs full-data epochs; reported runs: 1), on
     none | full (uniform) | full_spare | rand5 (class-stratified random 5%) | strat5 (stratified-equal 5% + SPARE weights)
Metrics: test WGA/avg right after pruning and after fine-tuning (best val WGA over FT evals, and final).
Output: results/ext/prune.jsonl
Reported run (one process per seed): python experiments/ext_prune.py --seeds S   (S = 0, 1, 2; defaults below)
results/ext/prune_ft2ep_partial.jsonl is an abandoned earlier grid (--ft_epochs 2, partial) and is not used.
"""
import argparse
import copy
import time

import numpy as np
import torch
import torch.nn.functional as F

from ext_common import load_D_noise, record_trajectory, build_ctx, append_jsonl, done_keys, ROOT
from selection.methods import METHODS, spare_factor
from train import train_model, evaluate, make_optimizer

p = argparse.ArgumentParser()
p.add_argument("--corr", type=float, default=0.95)
p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
p.add_argument("--bases", nargs="+", default=["erm", "spare"])
p.add_argument("--sparsities", type=float, nargs="+", default=[0.8, 0.9, 0.95])  # reported grid
p.add_argument("--scores", nargs="+", default=["magnitude", "snip_random", "snip_balanced"])
p.add_argument("--fts", nargs="+", default=["none", "full", "full_spare", "rand5", "strat5"])
p.add_argument("--ft_epochs", type=float, default=1.0)  # reported runs: 1 epoch (750 steps)
p.add_argument("--calib", type=int, default=1024)
p.add_argument("--out", default=f"{ROOT}/results/ext/prune.jsonl")
a = p.parse_args()

D = load_D_noise(a.corr, 0.0)
tr = D["train"]
dev = tr["Xf"].device
N = len(tr["y"])
BS = 64


def prunable(model):
    return [(n, p) for n, p in model.named_parameters() if p.dim() > 1]


def snip_scores(model, idx):
    model = copy.deepcopy(model)
    model.zero_grad()
    for i in range(0, len(idx), 256):
        b = idx[i:i + 256]
        F.cross_entropy(model(tr["Xf"][b]), tr["y"][b], reduction="sum").backward()
    return {n: (p.detach() * p.grad).abs() for n, p in prunable(model)}


def global_mask(scores, sparsity):
    flat = torch.cat([s.flatten() for s in scores.values()])
    k = int(sparsity * len(flat))
    thr = torch.kthvalue(flat, k).values if k > 0 else flat.min() - 1
    return {n: (s > thr).float() for n, s in scores.items()}


def apply_mask(model, mask):
    with torch.no_grad():
        for n, p in prunable(model):
            p.mul_(mask[n])


def finetune(model, mask, idx, w, steps, seed):
    gen = torch.Generator().manual_seed(seed)
    opt = make_optimizer(model, 0.01)
    if w is None:
        pick = torch.randint(len(idx), (steps * BS,), generator=gen)
    else:
        pw = torch.as_tensor(w, dtype=torch.float)
        pick = torch.multinomial(pw / pw.sum(), steps * BS, replacement=True, generator=gen)
    order = torch.as_tensor(idx)[pick].to(dev)
    best = {"val_wga": -1}
    ev = max(1, steps // 8)
    for s in range(steps):
        model.train()
        b = order[s * BS:(s + 1) * BS]
        loss = F.cross_entropy(model(tr["Xf"][b]), tr["y"][b])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        apply_mask(model, mask)
        if (s + 1) % ev == 0 or s == steps - 1:
            v = evaluate(model, D["val"])
            if v["wga"] > best["val_wga"]:
                best = {"val_wga": v["wga"], "test": evaluate(model, D["test"])}
    final = evaluate(model, D["test"])
    return best, final


keys = ["corr", "seed", "base", "sparsity", "score", "ft"]
done = done_keys(a.out, keys)
for seed in a.seeds:
    traj = record_trajectory(D, a.corr, seed, 0.0, "lenet")
    ctx = build_ctx(D, traj, "snap@1", seed)
    all_idx = np.arange(N)
    spare_w = spare_factor(ctx, all_idx)
    rng = np.random.RandomState(seed)
    calib = {"snip_random": torch.as_tensor(rng.choice(N, a.calib, replace=False)).to(dev),
             "snip_balanced": torch.as_tensor(METHODS["strat_random_equal"](ctx, a.calib / N, seed)["idx"]).to(dev)}
    o_rand = METHODS["random"](ctx, 0.05, seed)
    o_strat = METHODS["strat_random_equal"](ctx, 0.05, seed)
    ft_sets = {"full": (all_idx, None), "full_spare": (all_idx, spare_w), "rand5": (o_rand["idx"], None),
               "strat5": (o_strat["idx"], o_strat["weights"])}
    steps = int(a.ft_epochs * N / BS)
    for base in a.bases:
        t0 = time.time()
        dense, rd = train_model(D, weights=None if base == "erm" else torch.as_tensor(spare_w, dtype=torch.float),
                                epochs=20, lr=0.01, seed=seed, eval_every=1)
        dense_eval = evaluate(dense, D["test"])
        print(f"[dense {base} s{seed}] final WGA {dense_eval['wga']:.1f} avg {dense_eval['avg_acc']:.1f} "
              f"(best-val ckpt WGA {rd['test_wga']:.1f}) {time.time() - t0:.0f}s", flush=True)
        for sp in a.sparsities:
            for sc in a.scores:
                if sc == "magnitude":
                    scores = {n: p.detach().abs() for n, p in prunable(dense)}
                else:
                    scores = snip_scores(dense, calib[sc])
                mask = global_mask(scores, sp)
                layer_density = {n: round(m.mean().item(), 4) for n, m in mask.items()}
                for ft in a.fts:
                    if (a.corr, seed, base, sp, sc, ft) in done:
                        continue
                    m = copy.deepcopy(dense)
                    apply_mask(m, mask)
                    pr = evaluate(m, D["test"])
                    row = {"corr": a.corr, "seed": seed, "base": base, "sparsity": sp, "score": sc, "ft": ft,
                           "dense_test_wga": dense_eval["wga"], "dense_test_avg": dense_eval["avg_acc"],
                           "pruned_test_wga": pr["wga"], "pruned_test_avg": pr["avg_acc"],
                           "layer_density": layer_density}
                    if ft == "none":
                        row.update({"test_wga": pr["wga"], "test_avg_acc": pr["avg_acc"], "test_min_acc": pr["min_acc"],
                                    "final_test_wga": pr["wga"], "final_test_avg": pr["avg_acc"]})
                    else:
                        idx, w = ft_sets[ft]
                        best, final = finetune(m, mask, idx, w, steps, seed)
                        row.update({"test_wga": best["test"]["wga"], "test_avg_acc": best["test"]["avg_acc"],
                                    "test_min_acc": best["test"]["min_acc"], "final_test_wga": final["wga"],
                                    "final_test_avg": final["avg_acc"], "ft_steps": steps, "ft_n": int(len(idx))})
                    append_jsonl(a.out, row)
                    print(f"s{seed} {base:5s} sp={sp} {sc:13s} ft={ft:10s}: pruned WGA {pr['wga']:.1f} -> "
                          f"{row['test_wga']:.1f} (final {row['final_test_wga']:.1f}, avg {row['test_avg_acc']:.1f})",
                          flush=True)
