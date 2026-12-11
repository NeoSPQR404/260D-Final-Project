"""Shared experiment utilities: loading data on device, warm-up context for selection, result logging."""
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from data import load_all, to_device, get_device, set_seed, NUM_CLASSES  # noqa: E402
from train import train_model, predict, embed  # noqa: E402
from spare import infer_clusters  # noqa: E402

CACHE = os.environ.get("SPUCO_CACHE", os.path.join(ROOT, "results", "cache"))  # override to isolate runs (e.g. device benchmarks)


def load_D(corr, device=None):
    device = device or get_device()
    return {k: to_device(v, device) for k, v in load_all(corr).items()}


def warmup_context(D, corr, seed, warmup_epochs=2, feature="grad", lr=0.01, sil_k=-1, max_k=5,
                   el2n_seeds=1, verbose=True):
    """Train ERM on full data for `warmup_epochs`, then build the selection context.
    Cached on disk (keyed by corr/seed/warmup/k)."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"ctx_c{corr}_s{seed}_w{warmup_epochs}_k{sil_k}_m{max_k}_e{el2n_seeds}.pt")
    tr = D["train"]
    if os.path.exists(f):
        raw = torch.load(f, weights_only=False)
    else:
        t0 = time.time()
        probs_list, emb = [], None
        for es in range(el2n_seeds):
            model, _ = train_model(D, epochs=warmup_epochs, lr=lr, seed=seed * 100 + es, eval_every=10 ** 9)
            p = F.softmax(predict(model, tr["Xf"]), 1).cpu()
            probs_list.append(p)
            if es == 0:
                probs0 = p
                emb = embed(model, tr["Xf"]).cpu()
        y = tr["y"].cpu()
        onehot = F.one_hot(y, NUM_CLASSES).float()
        el2n = torch.stack([(p - onehot).norm(dim=1) for p in probs_list]).mean(0)
        cl = infer_clusters(probs0, y, k=sil_k, max_k=max_k, seed=seed)
        raw = {"probs": probs0, "emb": emb, "el2n": el2n, "cluster": cl["cluster"], "power": cl["power"],
               "sil": cl["sil"], "k": cl["k"], "warmup_time_s": time.time() - t0}
        atomic_save(raw, f)
    y = tr["y"].cpu().numpy()
    probs = raw["probs"].numpy()
    grad = probs - np.eye(NUM_CLASSES)[y]
    if feature == "grad":
        feat = grad
    elif feature == "grad+emb":
        e = raw["emb"].numpy()
        e = e / (np.linalg.norm(e, axis=1, keepdims=True).mean() + 1e-12)
        feat = np.concatenate([grad, e], 1)
    elif feature == "emb":
        feat = raw["emb"].numpy()
    else:
        raise ValueError(feature)
    ctx = {"feat": feat.astype(np.float32), "probs": probs, "y": y, "el2n": raw["el2n"].numpy(),
           "cluster": raw["cluster"].numpy(), "power": raw["power"].numpy(),
           "g": tr["g"].cpu().numpy(), "minority": (tr["s"] != tr["y"]).cpu().numpy(),
           "sil": raw["sil"], "k": raw["k"], "warmup_time_s": raw["warmup_time_s"]}
    if verbose:
        print(f"[ctx] corr={corr} seed={seed} warmup={warmup_epochs} k/class={ctx['k']} "
              f"sil={[round(s, 3) for s in ctx['sil']]}", flush=True)
    return ctx


def append_jsonl(path, row):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "a") as fh:
        fh.write(json.dumps(row) + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    with open(path) as fh:
        return [json.loads(l) for l in fh if l.strip()]


def atomic_save(obj, f):
    """torch.save via a temp file + rename, so parallel jobs never read a half-written cache file."""
    tmp = f"{f}.tmp{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, f)


def done_keys(path, keys):
    return {tuple(r.get(k) for k in keys) for r in read_jsonl(path)}
