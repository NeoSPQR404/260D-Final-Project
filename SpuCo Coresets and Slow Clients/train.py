"""Central training with per-example weights and best-validation-WGA model selection.

Weights are used as *sampling probabilities* (multinomial with replacement, epoch length =
number of selected examples) by default, which is how SPARE upsamples; `weight_mode="loss"`
instead uses uniform passes with a per-example weighted loss (CRAIG-style).
"""
import time

import torch
import torch.nn.functional as F

from data import NUM_GROUPS
from models import LeNet


@torch.no_grad()
def predict(model, Xf, bs=4096):
    model.eval()
    out = [model(Xf[i:i + bs]) for i in range(0, len(Xf), bs)]
    return torch.cat(out)


@torch.no_grad()
def embed(model, Xf, bs=4096):
    model.eval()
    return torch.cat([model.embed(Xf[i:i + bs]) for i in range(0, len(Xf), bs)])


@torch.no_grad()
def evaluate(model, d):
    logits = predict(model, d["Xf"])
    correct = (logits.argmax(1) == d["y"]).float()
    g = d["g"]
    cnt = torch.bincount(g, minlength=NUM_GROUPS).float()
    hit = torch.bincount(g, weights=correct, minlength=NUM_GROUPS)
    present = cnt > 0
    gacc = torch.where(present, hit / cnt.clamp(min=1), torch.full_like(cnt, float("nan")))
    minority = (d["s"] != d["y"])
    return {
        "avg_acc": correct.mean().item() * 100,
        "wga": gacc[present].min().item() * 100,
        "min_acc": correct[minority].mean().item() * 100,
        "maj_acc": correct[~minority].mean().item() * 100,
        "group_acc": [round(x * 100, 2) if x == x else None for x in gacc.tolist()],
    }


def make_optimizer(model, lr, momentum=0.9, wd=5e-4):
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)


def train_epoch(model, opt, Xf, y, idx, weights=None, bs=64, weight_mode="sample", gen=None,
                n_samples=None, loss_scale=1.0):
    """One epoch over subset `idx` (LongTensor of train indices, on device).
    weights: per-element of idx (same length) or None (uniform)."""
    model.train()
    m = len(idx) if n_samples is None else n_samples
    dev = Xf.device
    if weights is None or weight_mode == "loss":
        if m == len(idx):
            perm = torch.randperm(len(idx), generator=gen).to(dev)
        else:
            perm = torch.randint(len(idx), (m,), generator=gen).to(dev)
        order = idx[perm]
        w_order = None if weights is None else (weights / weights.mean())[perm]
    else:
        p = (weights / weights.sum()).cpu()
        pick = torch.multinomial(p, m, replacement=True, generator=gen).to(dev)
        order = idx[pick]
        w_order = None
    n_steps = 0
    for i in range(0, m, bs):
        b = order[i:i + bs]
        out = model(Xf[b])
        if w_order is None:
            loss = F.cross_entropy(out, y[b])
        else:
            loss = (F.cross_entropy(out, y[b], reduction="none") * w_order[i:i + bs]).mean()
        if loss_scale != 1.0:
            loss = loss * loss_scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        n_steps += 1
    return n_steps


def train_model(D, idx=None, weights=None, epochs=20, lr=0.01, bs=64, seed=0, weight_mode="sample",
                device=None, model=None, eval_every=1, verbose=False, reselect_fn=None, reselect_every=0):
    """D: dict of device splits ('train','val','test'). Returns (model, result dict).
    Model selection: test metrics at the epoch with best val WGA (ties -> later epoch is NOT taken)."""
    tr = D["train"]
    dev = tr["Xf"].device
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    if model is None:
        model = LeNet().to(dev)
    opt = make_optimizer(model, lr)
    if idx is None:
        idx = torch.arange(len(tr["y"]), device=dev)
    if weights is not None:
        weights = weights.to(dev).float()
    best = {"val_wga": -1}
    hist = []
    t0 = time.time()
    train_time = 0.0
    samples = 0
    for ep in range(1, epochs + 1):
        if reselect_fn is not None and reselect_every > 0 and ep > 1 and (ep - 1) % reselect_every == 0:
            ts = time.time()
            idx, weights = reselect_fn(model)
            train_time += time.time() - ts
        ts = time.time()
        train_epoch(model, opt, tr["Xf"], tr["y"], idx, weights, bs=bs, weight_mode=weight_mode, gen=gen)
        if dev.type == "mps":
            torch.mps.synchronize()
        train_time += time.time() - ts
        samples += len(idx)
        if ep % eval_every == 0 or ep == epochs:
            v = evaluate(model, D["val"])
            te = evaluate(model, D["test"])
            hist.append({"epoch": ep, "val_wga": v["wga"], "val_avg": v["avg_acc"], "test_wga": te["wga"],
                         "test_avg": te["avg_acc"], "test_min": te["min_acc"]})
            if verbose:
                print(f"ep {ep:3d} val wga {v['wga']:.1f} avg {v['avg_acc']:.1f} | test wga {te['wga']:.1f} "
                      f"avg {te['avg_acc']:.1f} min {te['min_acc']:.1f}", flush=True)
            if v["wga"] > best["val_wga"]:
                best = {"val_wga": v["wga"], "val_avg": v["avg_acc"], "epoch": ep,
                        "test": te}
    res = {
        "best_epoch": best["epoch"], "val_wga": best["val_wga"],
        "test_avg_acc": best["test"]["avg_acc"], "test_wga": best["test"]["wga"],
        "test_min_acc": best["test"]["min_acc"], "test_maj_acc": best["test"]["maj_acc"],
        "test_group_acc": best["test"]["group_acc"],
        "final_test_wga": hist[-1]["test_wga"], "final_test_avg": hist[-1]["test_avg"],
        "train_time_s": train_time, "wall_time_s": time.time() - t0, "samples_processed": samples,
        "n_train": len(idx), "history": hist,
    }
    return model, res
