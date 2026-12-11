"""Shared code for the data-selection extensions (E1 trajectories, E2 label noise, E3 pruning).

* apply_label_noise: flip a fraction of TRAIN labels (val/test stay clean), fixed noise seed.
* record_trajectory: ERM on full (possibly noisy) data with checkpoints every 1/ckpt epoch, storing
  per-example softmax outputs and losses (S2L-style training trajectories). Cached on disk.
* grouping(): SPARE-style per-class k-means (silhouette-chosen k) on a snapshot or a trajectory window.
* build_ctx(): selection context in the same format as experiments/common.warmup_context, so all
  methods in selection/methods.py work unchanged.
"""
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import ROOT, CACHE, load_D, append_jsonl, read_jsonl, done_keys, atomic_save  # noqa: F401
from data import NUM_CLASSES, set_seed
from models import LeNet, TinyNet
from train import make_optimizer, predict
from spare import infer_clusters

ARCHS = {"lenet": LeNet, "tiny": TinyNet}


def apply_label_noise(D, eta, noise_seed=0):
    """Symmetric label noise on the train split: each flipped label goes to a uniformly random OTHER class."""
    tr = D["train"]
    y = tr["y"].cpu().clone()
    N = len(y)
    noisy = torch.zeros(N, dtype=torch.bool)
    if eta > 0:
        g = torch.Generator().manual_seed(10_000 + noise_seed)
        flip = torch.randperm(N, generator=g)[: int(round(eta * N))]
        shift = torch.randint(1, NUM_CLASSES, (len(flip),), generator=g)
        y[flip] = (y[flip] + shift) % NUM_CLASSES
        noisy[flip] = True
    tr["y_clean"] = tr["y"].clone()
    tr["y"] = y.to(tr["y"].device)
    tr["noisy"] = noisy
    tr["g"] = tr["y"] * NUM_CLASSES + tr["s"]  # observed group (label, colour)
    return D


def load_D_noise(corr, eta=0.0, noise_seed=0):
    D = load_D(corr)
    return apply_label_noise(D, eta, noise_seed)


def record_trajectory(D, corr, seed, eta=0.0, arch="lenet", epochs=5, ckpt=4, lr=0.01, bs=64, verbose=True,
                      noise_seed=0):
    """Returns dict(probs (T,N,C) float16, loss (T,N) float32, t (T,) epochs, time_s)."""
    os.makedirs(CACHE, exist_ok=True)
    ns = f"_ns{noise_seed}" if noise_seed else ""  # noise draw (default 0 keeps the original cache names)
    f = os.path.join(CACHE, f"traj_c{corr}_n{eta}{ns}_s{seed}_{arch}_e{epochs}_k{ckpt}_lr{lr}.pt")
    if os.path.exists(f):
        return torch.load(f, weights_only=False)
    tr = D["train"]
    X, y = tr["Xf"], tr["y"]
    dev = X.device
    set_seed(seed)
    torch.manual_seed(seed)
    model = ARCHS[arch]().to(dev)
    opt = make_optimizer(model, lr)
    gen = torch.Generator().manual_seed(seed)
    N = len(y)
    nb = (N + bs - 1) // bs
    marks = set(int(round(nb * j / ckpt)) for j in range(1, ckpt + 1))
    probs, losses, ts = [], [], []
    t0 = time.time()
    train_s = 0.0
    for ep in range(epochs):
        perm = torch.randperm(N, generator=gen).to(dev)
        model.train()
        ts0 = time.time()
        for b in range(nb):
            i = perm[b * bs:(b + 1) * bs]
            loss = F.cross_entropy(model(X[i]), y[i])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if (b + 1) in marks:
                train_s += time.time() - ts0
                logits = predict(model, X)
                p = F.softmax(logits, 1)
                probs.append(p.cpu().half())
                losses.append(F.cross_entropy(logits, y, reduction="none").cpu())
                ts.append(ep + (b + 1) / nb)
                model.train()
                ts0 = time.time()
        if verbose:
            print(f"[traj {arch} c{corr} n{eta} s{seed}] epoch {ep + 1}/{epochs} ({time.time() - t0:.0f}s)", flush=True)
    out = {"probs": torch.stack(probs), "loss": torch.stack(losses), "t": np.array(ts),
           "time_s": time.time() - t0, "train_time_s": train_s,
           "n_params": sum(p.numel() for p in model.parameters())}
    atomic_save(out, f)
    return out


def _window(traj, t0, t1):
    t = traj["t"]
    return np.where((t > t0 - 1e-9) & (t <= t1 + 1e-9))[0]


def grouping_features(traj, spec):
    """spec: 'snap@E' (softmax at epoch E), 'traj@A-B' (concatenated softmax over checkpoints in (A,B]),
    'loss@A-B' (log-loss trajectory over (A,B])."""
    kind, rng = spec.split("@")
    if kind == "snap":
        e = float(rng)
        j = int(np.argmin(np.abs(traj["t"] - e)))
        return traj["probs"][j].float().numpy()
    a, b = map(float, rng.split("-"))
    w = _window(traj, a, b)
    if kind == "traj":
        P = traj["probs"][w].float().numpy()  # (T,N,C)
        return np.concatenate(list(P), 1) / np.sqrt(len(w))  # keep distances on the snapshot scale
    if kind == "loss":
        L = traj["loss"][w].numpy().T  # (N,T)
        return np.log1p(L) / np.sqrt(len(w))
    raise ValueError(spec)


def grouping(traj, y, spec, seed=0, max_k=5):
    Z = grouping_features(traj, spec)
    cl = infer_clusters(torch.from_numpy(Z), torch.as_tensor(y), k=-1, max_k=max_k, seed=seed)
    return cl


def purity_stats(cluster, y_obs, s, minority_true, noisy=None):
    """minority_recall: fraction of TRUE minority examples (clean label != colour, not noisy) that sit in a
    cluster whose most common observed (label,colour) group is a minority cell; also the fraction of noisy
    examples that do (they impersonate minority)."""
    cluster = np.asarray(cluster)
    g = np.asarray(y_obs) * NUM_CLASSES + np.asarray(s)
    nc = cluster.max() + 1
    tab = np.zeros((nc, 25))
    np.add.at(tab, (cluster, g), 1)
    maj = tab.argmax(1)
    min_cluster = (maj // 5) != (maj % 5)
    in_min = min_cluster[cluster]
    out = {"purity": float(tab.max(1).sum() / len(g)), "n_clusters": int(nc),
           "minority_recall": float(in_min[minority_true].mean()) if minority_true.any() else None}
    if noisy is not None and noisy.any():
        out["noisy_in_minority_clusters"] = float(in_min[noisy].mean())
        upw = in_min
        out["noise_share_of_minority_clusters"] = float(noisy[upw].mean()) if upw.any() else None
    return out


def build_ctx(D, traj, spec, seed, feat_time=1.0, max_k=5):
    """Selection context (same keys as common.warmup_context) with clusters from `spec` and
    facility-location features softmax(p) - onehot(y) from the snapshot at `feat_time`."""
    tr = D["train"]
    y = tr["y"].cpu().numpy()
    s = tr["s"].cpu().numpy()
    fixed_p = None
    psnap = None
    if spec.endswith("|psnap"):
        # e.g. "traj@0-5|psnap": trajectory clusters, but SPARE's power rule (p = 2 iff the class's silhouette
        # < 0.9) is evaluated on the 1-epoch SNAPSHOT clustering, the feature space the 0.9 threshold was
        # designed for. Chosen a priori (no result-dependent tuning of p).
        spec = spec[: -len("|psnap")]
        psnap = grouping(traj, y, "snap@1", seed=seed, max_k=max_k)["power"]
    elif "|p" in spec:  # e.g. "traj@0-5|p1": same clusters, SPARE power fixed (decouples grouping from weighting)
        spec, ptxt = spec.split("|p")
        fixed_p = float(ptxt)
    cl = grouping(traj, y, spec, seed=seed, max_k=max_k)
    if fixed_p is not None:
        cl["power"] = torch.full_like(cl["power"], fixed_p)
    if psnap is not None:
        # power is per example and constant within a class in both clusterings -> copy it per example
        cl["power"] = psnap.clone().to(cl["power"].dtype)
    j = int(np.argmin(np.abs(traj["t"] - feat_time)))
    probs = traj["probs"][j].float().numpy()
    feat = (probs - np.eye(NUM_CLASSES)[y]).astype(np.float32)
    y_clean = tr.get("y_clean", tr["y"]).cpu().numpy()
    noisy = tr["noisy"].numpy() if "noisy" in tr else np.zeros(len(y), bool)
    ctx = {"feat": feat, "probs": probs, "y": y, "el2n": np.linalg.norm(feat, axis=1),
           "cluster": cl["cluster"].numpy(), "power": cl["power"].numpy(), "sil": cl["sil"], "k": cl["k"],
           "g": y * NUM_CLASSES + s,  # observed cells
           "minority": (s != y_clean) & ~noisy,  # true minority (clean)
           "noisy": noisy, "s": s, "y_clean": y_clean}
    return ctx


# ------------------------------------------------------------------ E2: noise filters
def subset_ctx(ctx, keep):
    """Restrict a context to examples with keep=True. Returns (ctx', kept_global_indices)."""
    keep = np.asarray(keep, bool)
    kidx = np.where(keep)[0]
    out = {}
    for k, v in ctx.items():
        out[k] = v[keep] if isinstance(v, np.ndarray) and v.shape[:1] == keep.shape else v
    # re-index clusters densely, keep per-cluster power
    uniq, inv = np.unique(out["cluster"], return_inverse=True)
    out["cluster"] = inv.astype(np.int64)
    return out, kidx


def debiased_loss(D, ctx, corr, seed, eta, spec, arch="lenet", epochs=3, lr=0.01, bs=64, noise_seed=0):
    """Per-example loss (and argmax prediction) after each of `epochs` epochs of training WITH SPARE upsampling
    (weights 1/|cluster|^p, as sampling probabilities): a model that has been pushed off the spurious feature.
    Cached (v2 cache files also store predictions and are keyed by the noise draw)."""
    ns = f"_ns{noise_seed}" if noise_seed else ""
    f = os.path.join(CACHE, f"debl_v2_c{corr}_n{eta}{ns}_s{seed}_{arch}_{spec}_e{epochs}.pt")
    if os.path.exists(f):
        return torch.load(f, weights_only=False)
    from spare import spare_weights
    tr = D["train"]
    X, y = tr["Xf"], tr["y"]
    dev = X.device
    torch.manual_seed(seed + 777)
    model = ARCHS[arch]().to(dev)
    opt = make_optimizer(model, lr)
    gen = torch.Generator().manual_seed(seed + 777)
    w = spare_weights(torch.as_tensor(ctx["cluster"]), torch.as_tensor(ctx["power"]))
    p = (w / w.sum()).float()
    N = len(y)
    losses, preds = [], []
    t0 = time.time()
    for ep in range(epochs):
        pick = torch.multinomial(p, N, replacement=True, generator=gen).to(dev)
        model.train()
        for i in range(0, N, bs):
            b = pick[i:i + bs]
            loss = F.cross_entropy(model(X[b]), y[b])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        logits = predict(model, X)
        losses.append(F.cross_entropy(logits, y, reduction="none").cpu())
        preds.append(logits.argmax(1).cpu())
    out = {"loss": torch.stack(losses).numpy(), "pred": torch.stack(preds).numpy(), "time_s": time.time() - t0}
    atomic_save(out, f)
    return out


def minority_cluster_mask(ctx):
    """True for examples NOT in the largest inferred cluster of their (observed) class."""
    cl, y = ctx["cluster"], ctx["y"]
    big = np.zeros(len(cl), bool)
    for c in range(NUM_CLASSES):
        m = y == c
        ids, cnt = np.unique(cl[m], return_counts=True)
        big |= cl == ids[cnt.argmax()]
    return ~big


def gmm_noise_mask(loss, y, seed=0, restrict=None):
    """DivideMix-style: per class, 2-component GMM on log-loss; flag points whose posterior for the
    high-mean component is > 0.5. Returns boolean 'flagged as noisy'."""
    from sklearn.mixture import GaussianMixture
    z = np.log(np.asarray(loss) + 1e-8)
    flag = np.zeros(len(z), bool)
    for c in range(NUM_CLASSES):
        m = (y == c) if restrict is None else (y == c) & restrict
        if m.sum() < 10:
            continue
        gm = GaussianMixture(2, random_state=seed, reg_covar=1e-3).fit(z[m, None])
        hi = int(np.argmax(gm.means_.ravel()))
        flag[np.where(m)[0]] = gm.predict_proba(z[m, None])[:, hi] > 0.5
    return flag


def noise_filter(name, D, ctx, traj, corr, seed, eta, spec, noise_seed=0):
    """Returns keep mask (N,) and info.
    name: none | oracle | gmm_erm | gmm_spare | traj_gmm | traj_persist | spare_disagree."""
    N = len(ctx["y"])
    if name == "none":
        return np.ones(N, bool), {}
    if name == "oracle":
        return ~ctx["noisy"], {}
    if name == "spare_disagree":
        # Revised filter (final report), designed after traj_persist failed on held-out settings (corr 0.99: ERM
        # never learns the minority's core feature, so true minority looks like noise; 10% noise: ERM confidence
        # is capped near 1 - eta, so a fixed 0.8 threshold misses noise). Ask a model that HAS been debiased
        # instead: train 3 epochs with SPARE's label-free group-balanced sampling, then flag an example in a
        # SPARE minority cluster if that model's prediction (argmax, no threshold) disagrees with its label at
        # the last 2 epochs. A true minority example (core feature of its label, spurious feature of another
        # class) is predicted as its label; a flipped label looks exactly like a majority example of its original
        # class and is predicted as that class. Uses observed labels, SPARE clusters and model outputs only.
        M = minority_cluster_mask(ctx)
        dl = debiased_loss(D, ctx, corr, seed, eta, spec, noise_seed=noise_seed)
        pred = dl["pred"][-2:]
        flag = M & (pred != ctx["y"][None]).all(0)
        return ~flag, {"filter_time_s": dl["time_s"], "n_candidates": int(M.sum())}
    if name in ("traj_gmm", "traj_persist"):
        # Ours: only examples in SPARE's *minority* clusters (all but the largest cluster of their class) are
        # candidates; noise = never learned by ERM late in the trajectory (epochs (2,5]), whereas true minority
        # examples are learned late (once digit shape is picked up).
        M = minority_cluster_mask(ctx)
        w = _window(traj, 2, 5)
        if name == "traj_gmm":
            loss = traj["loss"][w].numpy().mean(0)
            flag = gmm_noise_mask(loss, ctx["y"], seed, restrict=M)
        else:
            # Label-free persistence: flag if ONE class other than the observed label keeps probability > 0.8
            # at every checkpoint of the window. Uses only observed labels and model outputs -- no colour /
            # group label. (An earlier version used the true colour ctx["s"]; that was a group-label leak and
            # also flagged well-learned s == y examples in impure minority clusters. Rows produced with it are
            # in results/ext/train_superseded.jsonl.)
            y = ctx["y"]
            pmin = traj["probs"][w].float().numpy().min(0)  # (N, C): min prob of each class over the window
            pmin[np.arange(len(y)), y] = -1.0  # exclude the observed label
            flag = M & (pmin.max(1) > 0.8)
        return ~flag, {"filter_time_s": 0.0, "n_candidates": int(M.sum())}
    if name == "gmm_erm":  # loss of the plain-ERM trajectory, mean over epochs (0,3]
        w = _window(traj, 0, 3)
        loss = traj["loss"][w].numpy().mean(0)
        t = 0.0
    elif name == "gmm_spare":
        dl = debiased_loss(D, ctx, corr, seed, eta, spec, noise_seed=noise_seed)
        loss = dl["loss"].mean(0)
        t = dl["time_s"]
    else:
        raise ValueError(name)
    flag = gmm_noise_mask(loss, ctx["y"], seed)
    return ~flag, {"filter_time_s": t}
