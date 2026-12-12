"""
PyTorch port of the pilot, on real SpuCoMNIST (spuco library).

Pieces
  load_data          SpuCoMNIST train / val / test as in-memory tensors (cached to disk), with class y and colour s
  new_model          spuco's LeNet (same architecture as the SpuCo paper)
  sgd_train          plain / weighted-sampling / delayed (Hogwild-proxy) SGD on a flat parameter vector
  evaluate           worst-group, balanced mean, minority mean, majority mean, train-weighted average
  spare_weights      SPARE group inference (per-class k-means on softmax outputs, k by silhouette) -> sampling weights
  fed_spare_weights  the same with clusters formed across all clients by federated Lloyd iterations; every quantity
                     the server sees is a per-centroid sum or count, so it can go through secure aggregation
  partition          iid | concentrated (minority groups on a few clients) | dirichlet (over groups)
  central            centralized ERM / SPARE with early stopping on validation worst-group accuracy
  fedavg             FedAvg with partial participation and optional client-local or federated SPARE
  async_fl           event-driven asynchronous FL: FedAsync-style mixing or ACE-style all-client cache, slow clients

Everything is CPU-friendly: one LeNet epoch over SpuCoMNIST takes a few seconds.
"""
import copy, math, os, time
from collections import deque

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters

import matplotlib, matplotlib.cm
if not hasattr(matplotlib.cm, "get_cmap"):  # spuco 2.0.3 calls a function matplotlib >= 3.9 removed
    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap

CLASSES = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
K = 5  # classes = colours


# ----------------------------------------------------------------------------------------------------------- data
def load_data(root, difficulty="large", strength=0.995, cache_dir=None):
    """Returns {'train','val','test'} -> (X float32 [N,3,28,28], y long [N], s long [N]).
    val / test have no correlation (colours uniform), as in SpuCo; the test split is balanced over the 25 groups."""
    from spuco.datasets import SpuCoMNIST, SpuriousFeatureDifficulty
    diff = {"large": SpuriousFeatureDifficulty.MAGNITUDE_LARGE, "medium": SpuriousFeatureDifficulty.MAGNITUDE_MEDIUM,
            "small": SpuriousFeatureDifficulty.MAGNITUDE_SMALL}[difficulty]
    cache_dir = cache_dir or os.path.join(root, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    out = {}
    for split in ("train", "val", "test"):
        tag = f"{difficulty}_{strength}" if split == "train" else difficulty
        f = os.path.join(cache_dir, f"spucomnist_{split}_{tag}.pt")
        if not os.path.exists(f):
            kw = dict(root=root, spurious_feature_difficulty=diff, classes=CLASSES, split=split, download=False)
            if split == "train":
                kw["spurious_correlation_strength"] = strength
            ds = SpuCoMNIST(**kw)
            ds.initialize()
            X = torch.stack([ds[i][0] for i in range(len(ds))]).float()
            torch.save((X, torch.tensor(ds.labels), torch.tensor(ds.spurious)), f)
        out[split] = torch.load(f)
    return out


def group_ids(y, s):
    return y * K + s


# ---------------------------------------------------------------------------------------------------------- model
def new_model(seed):
    from spuco.models import model_factory
    torch.manual_seed(seed)
    return model_factory("lenet", (3, 28, 28), K, pretrained=False)


def get_vec(model):
    return parameters_to_vector(model.parameters()).detach().clone()


def set_vec(model, v):
    """Copy v into the model's parameters. (torch's vector_to_parameters makes the parameters VIEWS of v, so
    training would then overwrite v in place -- e.g. the FedAvg global model during a client's local update.)"""
    vector_to_parameters(v.detach().clone(), model.parameters())


# ------------------------------------------------------------------------------------------------------- training
def sgd_train(model, X, y, *, lr, wd=0.0, momentum=0.0, bs=32, epochs=1, weights=None, gen=None, opt=None,
              delay=0):
    """Trains `model` in place. weights: per-example sampling weights (draws len(X) examples with replacement per
    epoch, like spuco's SpareTrain); None = shuffle without replacement. opt: pass an optimizer to keep momentum
    across calls (centralized training); otherwise a fresh SGD is made (a federated client).
    delay > 0: Hogwild proxy, each gradient is computed at a uniformly random iterate up to `delay` steps old."""
    n = len(y)
    opt = opt or torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=momentum)
    shadow = copy.deepcopy(model) if delay > 0 else None
    past = deque(maxlen=delay + 1)
    model.train()
    for _ in range(epochs):
        if weights is None:
            order = torch.randperm(n, generator=gen)
        else:
            order = torch.multinomial(weights, n, replacement=True, generator=gen)
        for b in range(0, n, bs):
            idx = order[b:b + bs]
            if delay > 0:
                past.append(get_vec(model))
                d = int(torch.randint(0, len(past), (1,), generator=gen))
                set_vec(shadow, past[-1 - d])
                shadow.zero_grad()
                F.cross_entropy(shadow(X[idx]), y[idx]).backward()
                for p, q in zip(model.parameters(), shadow.parameters()):
                    p.grad = q.grad.clone()
            else:
                opt.zero_grad()
                F.cross_entropy(model(X[idx]), y[idx]).backward()
            opt.step()
    return model


@torch.no_grad()
def predict(model, X, bs=2000, probs=False):
    model.eval()
    out = torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])
    return out.softmax(1) if probs else out.argmax(1)


@torch.no_grad()
def evaluate(model, split, train_split=None):
    """Accuracies as fractions. avg_trainweighted weights group accuracies by the training group frequencies
    (what spuco's Evaluator and the SpuCo paper call 'average accuracy')."""
    X, y, s = split
    pred = predict(model, X)
    g = group_ids(y, s)
    acc = {}
    for gi in range(K * K):
        m = g == gi
        if m.any():
            acc[gi] = (pred[m] == y[m]).float().mean().item()
    res = dict(wga=min(acc.values()), balanced=float(np.mean(list(acc.values()))),
               minority=float(np.mean([a for gi, a in acc.items() if gi // K != gi % K])),
               majority=float(np.mean([a for gi, a in acc.items() if gi // K == gi % K])))
    if train_split is not None:
        gt = group_ids(train_split[1], train_split[2])
        w = torch.bincount(gt, minlength=K * K).float() / len(gt)
        res["avg_trainweighted"] = float(sum(w[gi] * a for gi, a in acc.items()))
    return res


# ----------------------------------------------------------------------------------------------------------- SPARE
def _kmeans(Z, k, seed):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Z)
    return km.labels_, km.cluster_centers_


def _weights_from_clusters(y, labels, sizes, powers):
    """w_i = 1 / |cluster(i)|^power(class), then normalised so every class has total weight 1 (as spuco)."""
    w = np.array([1.0 / sizes[(int(c), int(l))] ** powers[int(c)] for c, l in zip(y, labels)])
    for c in range(K):
        m = y == c
        if m.any():
            w[m] /= w[m].sum()
    return w


def spare_weights(probs, y, max_clusters=5, sil_threshold=0.9, high_power=2, seed=0):
    """SPARE (Yang et al. 2024) as implemented in spuco: per class, k-means on the softmax outputs with k in
    2..max_clusters chosen by silhouette; sampling power 1 if silhouette >= threshold else high_power.
    Returns (weights, info) where info has cluster labels per example."""
    from sklearn.metrics import silhouette_score
    probs, y = np.asarray(probs), np.asarray(y)
    labels = np.zeros(len(y), int)
    sizes, powers, sils = {}, {}, {}
    for c in range(K):
        ids = np.where(y == c)[0]
        if len(ids) < 2:
            powers[c] = 1
            sizes[(c, 0)] = len(ids)
            continue
        Z = probs[ids]
        best = None
        for k in range(2, min(max_clusters, len(ids) - 1) + 1):
            lab, _ = _kmeans(Z, k, seed)
            if len(set(lab)) < 2:
                continue
            sc = silhouette_score(Z, lab)
            if best is None or sc > best[0]:
                best = (sc, lab)
        if best is None:
            best = (1.0, np.zeros(len(ids), int))
        sils[c], lab = best
        labels[ids] = lab
        for l in set(lab):
            sizes[(c, int(l))] = int((lab == l).sum())
        powers[c] = 1 if sils[c] >= sil_threshold else high_power
    return _weights_from_clusters(y, labels, sizes, powers), dict(labels=labels, sizes=sizes, powers=powers, sil=sils)


def fed_spare_weights(probs_list, y_list, max_clusters=5, sil_threshold=0.9, high_power=2, iters=30, seed=0):
    """Federated SPARE. probs_list[k], y_list[k]: softmax outputs of the current global model on client k's data
    (computed locally). Per class, the server runs federated Lloyd iterations: each round it broadcasts centroids,
    clients return per-centroid sums and counts, the server averages. k is chosen with the *simplified* silhouette
    (distance to own vs nearest other centroid), whose per-client sums are again aggregatable. Initial centroids:
    k-means++ on a small random sample (a simulation shortcut; in deployment, a DP sample or random init).
    Returns per-client weight arrays and info."""
    rng = np.random.default_rng(seed)
    P = [np.asarray(p) for p in probs_list]
    Y = [np.asarray(v) for v in y_list]
    cent_by_class, powers, sizes, sils = {}, {}, {}, {}
    for c in range(K):
        Zs = [p[v == c] for p, v in zip(P, Y)]
        n_c = sum(len(z) for z in Zs)
        if n_c < 2:
            cent_by_class[c] = np.zeros((1, K)); powers[c] = 1; sizes[(c, 0)] = n_c
            continue
        pool = np.concatenate([z[rng.random(len(z)) < min(1.0, 2000 / n_c)] for z in Zs if len(z)])
        best = None
        for k in range(2, max_clusters + 1):
            if len(pool) <= k:
                break
            _, C = _kmeans(pool, k, seed)
            for _ in range(iters):  # federated Lloyd: sums and counts per centroid, summed over clients
                S = np.zeros_like(C); N = np.zeros(k)
                for z in Zs:
                    if len(z) == 0:
                        continue
                    a = ((z[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
                    np.add.at(S, a, z); N += np.bincount(a, minlength=k)
                newC = np.where(N[:, None] > 0, S / np.maximum(N, 1)[:, None], C)
                if np.allclose(newC, C):
                    break
                C = newC
            # simplified silhouette, aggregated over clients
            tot, cnt = 0.0, 0
            for z in Zs:
                if len(z) == 0:
                    continue
                d = np.sqrt(((z[:, None, :] - C[None]) ** 2).sum(-1))
                ds = np.sort(d, 1)
                a_, b_ = ds[:, 0], ds[:, 1]
                tot += float(np.sum((b_ - a_) / np.maximum(np.maximum(a_, b_), 1e-12))); cnt += len(z)
            sc = tot / cnt
            if best is None or sc > best[0]:
                best = (sc, C, N)
        sils[c], cent_by_class[c], N = best
        for l in range(len(N)):
            sizes[(c, l)] = int(N[l])
        powers[c] = 1 if sils[c] >= sil_threshold else high_power
    # each client labels its own examples with the global centroids and weights them with the global counts
    out = []
    for p, v in zip(P, Y):
        lab = np.zeros(len(v), int)
        for c in range(K):
            m = v == c
            if m.any():
                lab[m] = ((p[m][:, None, :] - cent_by_class[c][None]) ** 2).sum(-1).argmin(1)
        w = np.array([1.0 / max(sizes[(int(c), int(l))], 1) ** powers[int(c)] for c, l in zip(v, lab)])
        out.append((w, lab))
    # global per-class normalisation (every class total weight 1), from aggregated counts only
    cls_mass = {c: sum(sizes[(c, l)] / max(sizes[(c, l)], 1) ** powers[c]
                       for (cc, l) in sizes if cc == c) for c in range(K)}
    ws = [np.array([wi / cls_mass[int(c)] for wi, c in zip(w, v)]) for (w, _), v in zip(out, Y)]
    return ws, dict(labels=[lab for _, lab in out], sizes=sizes, powers=powers, sil=sils)


def cluster_purity(labels, y, s):
    """For each inferred cluster: size and fraction of minority (y != s) examples."""
    res = {}
    for c in range(K):
        for l in np.unique(labels[y == c]):
            m = (y == c) & (labels == l)
            res[(c, int(l))] = (int(m.sum()), float((s[m] != c).mean()))
    return res


# ------------------------------------------------------------------------------------------------------ partitions
def partition(train, n_clients, mode, seed=0, n_minority_clients=2, alpha=1.0):
    """iid: random equal split. concentrated: majority-group examples split evenly, ALL minority-group examples
    on the first n_minority_clients clients. dirichlet: each of the 25 groups split across clients with
    Dirichlet(alpha) proportions (small alpha = groups concentrated on few clients)."""
    _, y, s = train
    y, s = y.numpy(), s.numpy()
    rng = np.random.default_rng(seed)
    n = len(y)
    if mode == "iid":
        idx = rng.permutation(n)
        return [np.sort(idx[k::n_clients]) for k in range(n_clients)]
    if mode == "concentrated":
        mino = rng.permutation(np.where(s != y)[0]); maj = rng.permutation(np.where(s == y)[0])
        parts = [list(maj[k::n_clients]) for k in range(n_clients)]
        for j, i in enumerate(mino):
            parts[j % n_minority_clients].append(i)
        return [np.sort(np.array(p)) for p in parts]
    if mode == "dirichlet":
        parts = [[] for _ in range(n_clients)]
        g = y * K + s
        for gi in np.unique(g):
            ids = rng.permutation(np.where(g == gi)[0])
            cuts = (np.cumsum(rng.dirichlet(alpha * np.ones(n_clients)))[:-1] * len(ids)).astype(int)
            for k, chunk in enumerate(np.split(ids, cuts)):
                parts[k].extend(chunk)
        return [np.sort(np.array(p, dtype=int)) for p in parts]
    raise ValueError(mode)


def minority_counts(train, parts):
    _, y, s = train
    return np.array([int((y[p] != s[p]).sum()) for p in parts]), np.array([len(p) for p in parts])


# ---------------------------------------------------------------------------------------------------- centralized
def central(data, method="erm", epochs=50, lr=1e-3, wd=1e-2, momentum=0.9, bs=32, seed=0,
            infer_epochs=1, infer_lr=1e-3, infer_wd=1e-2, spare_kw=None, log=print):
    """Centralized ERM or SPARE with early stopping on validation worst-group accuracy (SpuCo protocol)."""
    tr, va, te = data["train"], data["val"], data["test"]
    X, y, s = tr
    gen = torch.Generator().manual_seed(seed)
    model = new_model(seed)
    weights, info = None, {}
    if method == "spare":
        opt = torch.optim.SGD(model.parameters(), lr=infer_lr, weight_decay=infer_wd, momentum=momentum)
        sgd_train(model, X, y, lr=infer_lr, bs=bs, epochs=infer_epochs, gen=gen, opt=opt)
        w, inf = spare_weights(predict(model, X, probs=True).numpy(), y.numpy(), seed=seed, **(spare_kw or {}))
        weights = torch.tensor(w, dtype=torch.float)
        info = dict(powers=inf["powers"], sil={c: float(v) for c, v in inf["sil"].items()},
                    purity={str(k): v for k, v in cluster_purity(inf["labels"], y.numpy(), s.numpy()).items()})
    opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=momentum)
    best, hist = None, []
    for e in range(epochs):
        sgd_train(model, X, y, lr=lr, bs=bs, epochs=1, weights=weights, gen=gen, opt=opt)
        v = evaluate(model, va)
        hist.append((e, v["wga"], v["balanced"]))
        if best is None or v["wga"] > best[0]:
            best = (v["wga"], e, get_vec(model))
        log(f"{method} seed {seed} epoch {e}: val WGA {v['wga']:.3f} balanced {v['balanced']:.3f}")
    set_vec(model, best[2])
    res = evaluate(model, te, tr)
    res.update(best_epoch=best[1], best_val_wga=best[0], val_hist=hist, **info)
    return res


def _eval_point(model, data, hist, t):
    """Test metrics plus validation worst-group accuracy at one checkpoint."""
    ev = evaluate(model, data["test"], data["train"])
    ev["val_wga"] = evaluate(model, data["val"])["wga"]
    hist.append((t, ev))
    return ev


def _summary(hist):
    """final = last checkpoint; selected = checkpoint with the best validation worst-group accuracy (first max)."""
    best = max(range(len(hist)), key=lambda i: (hist[i][1]["val_wga"], -i))
    return dict(final=hist[-1][1], selected=dict(hist[best][1], at=hist[best][0]))


# -------------------------------------------------------------------------------------------------------- FedAvg
def fedavg(data, parts, rounds, *, local_epochs=1, lr=1e-2, wd=1e-2, momentum=0.0, bs=32, frac=1.0,
           spare=None, spare_round=1, eval_every=5, seed=0, spare_kw=None, log=print):
    """spare: None | 'client' (each client runs SPARE on its own data) | 'federated' (global clusters, weights
    from global counts; aggregation weight = client's share of the reweighted objective)."""
    tr, te = data["train"], data["test"]
    X, y, s = tr
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = new_model(seed)
    w_glob = get_vec(model)
    n_cl = len(parts)
    sw = [None] * n_cl
    agg = np.array([len(p) for p in parts], float)
    hist, info = [], {}
    for r in range(1, rounds + 1):
        if spare and r == spare_round + 1:
            set_vec(model, w_glob)
            probs = [predict(model, X[p], probs=True).numpy() for p in parts]
            ys = [y[p].numpy() for p in parts]
            if spare == "client":
                ws = [spare_weights(pr, yy, seed=seed, **(spare_kw or {}))[0] for pr, yy in zip(probs, ys)]
            else:
                ws, inf = fed_spare_weights(probs, ys, seed=seed, **(spare_kw or {}))
                agg = np.array([w.sum() for w in ws])
                info = dict(powers=inf["powers"], sizes={str(k): v for k, v in inf["sizes"].items()})
            sw = [torch.tensor(w, dtype=torch.float) for w in ws]
        chosen = rng.choice(n_cl, max(1, int(round(frac * n_cl))), replace=False)
        acc, tot = torch.zeros_like(w_glob), 0.0
        for k in chosen:
            set_vec(model, w_glob)
            p = parts[k]
            sgd_train(model, X[p], y[p], lr=lr, wd=wd, momentum=momentum, bs=bs, epochs=local_epochs,
                      weights=sw[k], gen=gen)
            acc += agg[k] * get_vec(model); tot += agg[k]
        w_glob = acc / tot
        if r % eval_every == 0 or r == rounds:
            set_vec(model, w_glob)
            ev = _eval_point(model, data, hist, r)
            log(f"fedavg r{r}: WGA {ev['wga']:.3f} minority {ev['minority']:.3f} majority {ev['majority']:.3f}")
    return dict(hist=hist, **_summary(hist), **info)


# ---------------------------------------------------------------------------------------------- asynchronous FL
def async_fl(data, parts, horizon, *, slow=(), slow_factor=5.0, agg="fedasync", alpha=0.5, local_epochs=1,
             lr=1e-2, wd=1e-2, momentum=0.0, bs=32, spare=None, spare_time=2.0, eval_every=5.0, seed=0,
             rate_correct=False, spare_kw=None, log=print):
    """Event-driven simulation. A fast client needs 1 time unit per local epoch, a client in `slow` needs
    slow_factor units (+-5% jitter). On each arrival:
      fedasync: w <- (1-a) w + a w_k, a = min(0.9, alpha * m_k / sqrt(1 + staleness))
      ace     : server caches every client's latest model, w = weighted mean of the cache (all-client engagement)
    m_k = 1, or the client's federated-SPARE weight mass (normalised to mean 1) once SPARE is on.
    rate_correct: multiply a by (estimated update rate of k)^-1 relative to the mean rate (fedasync only), so a slow
    client's total influence matches its data share.
    Logs per-client update counts and the effective spurious correlation seen by the server."""
    tr, te = data["train"], data["test"]
    X, y, s = tr
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = new_model(seed)
    w = get_vec(model); version = 0
    n_cl = len(parts)
    dur = np.array([slow_factor if k in slow else 1.0 for k in range(n_cl)])
    events = [(dur[k] * (1 + 0.05 * rng.random()), k, 0, w.clone()) for k in range(n_cl)]
    sw = [None] * n_cl; mass = np.ones(n_cl)
    cache = [w.clone() for _ in range(n_cl)]
    size = np.array([len(p) for p in parts], float)
    counts = np.zeros(n_cl, int)
    done_spare = spare is None
    hist, next_eval = [], eval_every
    while True:
        events.sort(key=lambda e: e[0])
        t, k, v0, w0 = events.pop(0)
        while next_eval <= min(t, horizon) + 1e-9:
            set_vec(model, w); ev = _eval_point(model, data, hist, next_eval)
            log(f"async t={next_eval:.0f}: WGA {ev['wga']:.3f} minority {ev['minority']:.3f}")
            next_eval += eval_every
        if t > horizon:
            break
        if not done_spare and t >= spare_time:
            set_vec(model, w)
            probs = [predict(model, X[p], probs=True).numpy() for p in parts]
            ys = [y[p].numpy() for p in parts]
            if spare == "client":
                ws = [spare_weights(pr, yy, seed=seed, **(spare_kw or {}))[0] for pr, yy in zip(probs, ys)]
            else:
                ws, _ = fed_spare_weights(probs, ys, seed=seed, **(spare_kw or {}))
                m = np.array([x.sum() for x in ws]); mass = m / m.mean()
            sw = [torch.tensor(x, dtype=torch.float) for x in ws]
            done_spare = True
        set_vec(model, w0)
        p = parts[k]
        sgd_train(model, X[p], y[p], lr=lr, wd=wd, momentum=momentum, bs=bs, epochs=local_epochs, weights=sw[k],
                  gen=gen)
        wk = get_vec(model)
        counts[k] += 1
        if agg == "ace":
            cache[k] = wk
            wt = size * mass
            w = sum(float(a) * c for a, c in zip(wt / wt.sum(), cache))
        else:
            a = alpha * mass[k] / math.sqrt(1 + (version - v0))
            if rate_correct:
                rate = counts / max(t, 1e-9)
                a *= rate.mean() / max(rate[k], 1e-9)
            a = min(0.9, a)
            w = (1 - a) * w + a * wk
        version += 1
        events.append((t + dur[k] * (1 + 0.05 * rng.random()), k, version, w.clone()))
    m_k, n_k = minority_counts(tr, parts)
    eff_minority = float((counts * m_k).sum() / (counts * n_k).sum())
    return dict(hist=hist, **_summary(hist), counts=counts.tolist(), eff_minority_share=eff_minority,
                eff_spurious_corr=1 - eff_minority)
