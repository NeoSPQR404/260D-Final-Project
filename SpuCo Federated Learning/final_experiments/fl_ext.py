"""
Extensions for the post-presentation experiments (Dec 7, 2026). Builds on ../spuco_fl/fl_spuco.py without changing it.

New pieces
  new_model          also calls spuco.utils.set_seed, so the initial weights are reproducible (spuco reseeds torch
                     inside model_factory from its own seed, which is random unless set)
  load               data for any correlation strength: 0.95 / 0.995 our cached draw, others a seeded spuco draw;
                     validation and test splits are shared by all strengths
  local_train        sgd_train plus a fixed number of steps (Hogwild limit) and a CVaR loss (label-free DRO)
  oracle_weights     group-balanced sampling weights from the TRUE groups (upper bound for inferred groups)
  fed_spare_weights  federated SPARE as before, plus optional Gaussian noise on every aggregate (central DP)
  central2           ERM / SPARE / oracle-balanced / GroupDRO (true groups), early stopping on validation WGA
  fedavg2            FedAvg with per-client participation probabilities and FedAU aggregation
  async2             async FL with aggregators fedasync | cache | cache_size | cache_uniform | fedbuff | fsw | delta,
                     logging each client's share of the server model for the weight-aware effective correlation

Notation (as on the slides)
  n_k, m_k   examples / minority-group examples on client k;  u_k  updates the server received from client k
  lambda_k   client k's federated-SPARE mass (sum of its sampling weights), normalised to mean 1
  M_k        minority share of client k's TRAINING distribution (m_k/n_k under ERM, larger after reweighting)
  omega_k    client k's long-run share of the server model (time-averaged mixing share, or applied update mass)
  rho_eff    = 1 - sum_k u_k m_k / sum_k u_k n_k                       (counts only)
  rho_eff_w  = 1 - sum_k omega_k M_k / sum_k omega_k                   (weight- and reweighting-aware)
"""
import math, os, sys

import numpy as np
import torch
import torch.nn.functional as Fn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "spuco_fl"))
import fl_spuco as B
from fl_spuco import K, get_vec, set_vec, predict, evaluate, minority_counts, partition, _eval_point, _summary

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


# ---------------------------------------------------------------------------------------------------------- setup
def new_model(seed):
    from spuco.models import model_factory
    from spuco.utils import set_seed
    set_seed(seed)
    torch.manual_seed(seed)
    return model_factory("lenet", (3, 28, 28), K, pretrained=False)


B.new_model = new_model  # every function in fl_spuco now starts from a seeded model


def load(corr):
    c = os.path.join(DATA, "cache")
    tr = os.path.join(c, f"spucomnist_train_large_{corr}.pt")
    if not os.path.exists(tr):
        tr = os.path.join(c, f"spucomnist_train_large_{corr}_seed0.pt")   # built by build_data.py
    return {"train": torch.load(tr), "val": torch.load(os.path.join(c, "spucomnist_val_large.pt")),
            "test": torch.load(os.path.join(c, "spucomnist_test_large.pt"))}


# ------------------------------------------------------------------------------------------------------- training
def local_train(model, X, y, *, lr, wd=0.0, momentum=0.0, bs=32, epochs=1, steps=None, weights=None, gen=None,
                loss="ce", cvar_alpha=0.2):
    """Same as fl_spuco.sgd_train (identical random draws) when steps is None and loss='ce'.
    steps: run exactly this many minibatch steps, each drawn independently (Hogwild limit uses steps=1).
    loss='cvar': CVaR_alpha of the minibatch losses = mean of the top ceil(alpha*B) losses (FedSRCVaR-style,
    label-free distributionally robust)."""
    n = len(y)
    opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=momentum)
    model.train()

    def step(idx):
        opt.zero_grad()
        l = Fn.cross_entropy(model(X[idx]), y[idx], reduction="none")
        if loss == "cvar":
            l = l.topk(max(1, math.ceil(cvar_alpha * len(idx)))).values
        l.mean().backward()
        opt.step()

    if steps is not None:
        for _ in range(steps):
            idx = (torch.randint(0, n, (bs,), generator=gen) if weights is None
                   else torch.multinomial(weights, bs, replacement=True, generator=gen))
            step(idx)
        return model
    for _ in range(epochs):
        order = (torch.randperm(n, generator=gen) if weights is None
                 else torch.multinomial(weights, n, replacement=True, generator=gen))
        for b in range(0, n, bs):
            step(order[b:b + bs])
    return model


# -------------------------------------------------------------------------------------------------- group weights
def oracle_weights(y_list, s_list):
    """w_i = 1/|g(i)| with the true global group sizes, normalised so every class has total weight 1.
    Same form as SPARE with power 1 and perfect clusters."""
    G = np.zeros(K * K)
    for y, s in zip(y_list, s_list):
        G += np.bincount(np.asarray(y) * K + np.asarray(s), minlength=K * K)
    n_groups = {c: int((G[c * K:(c + 1) * K] > 0).sum()) for c in range(K)}
    out = []
    for y, s in zip(y_list, s_list):
        y, s = np.asarray(y), np.asarray(s)
        g = y * K + s
        out.append(np.array([1.0 / G[gi] / n_groups[c] for gi, c in zip(g, y)]))
    return out


def fed_spare_weights(probs_list, y_list, max_clusters=5, sil_threshold=0.9, high_power=2, iters=30, seed=0,
                      dp_sigma=0.0):
    """fl_spuco.fed_spare_weights (identical when dp_sigma=0) plus central DP: Gaussian noise N(0, dp_sigma^2) on
    every aggregate the server reads (per-centroid sums S, counts N, the silhouette sum and count, final sizes).
    info['n_queries'][c] = how many aggregates each example of class c contributed to (for the privacy budget)."""
    rng = np.random.default_rng(seed)
    nz = np.random.default_rng(seed + 7919)
    noise = (lambda shape: nz.normal(0, dp_sigma, shape)) if dp_sigma > 0 else (lambda shape: 0.0)
    P = [np.asarray(p) for p in probs_list]
    Y = [np.asarray(v) for v in y_list]
    cent_by_class, powers, sizes, sils, nq = {}, {}, {}, {}, {}
    for c in range(K):
        Zs = [p[v == c] for p, v in zip(P, Y)]
        n_c = sum(len(z) for z in Zs)
        nq[c] = 0
        if n_c < 2:
            cent_by_class[c] = np.zeros((1, K)); powers[c] = 1; sizes[(c, 0)] = n_c
            continue
        pool = np.concatenate([z[rng.random(len(z)) < min(1.0, 2000 / n_c)] for z in Zs if len(z)])
        best = None
        for k in range(2, max_clusters + 1):
            if len(pool) <= k:
                break
            _, C = B._kmeans(pool, k, seed)
            for _ in range(iters):
                S = np.zeros_like(C); N = np.zeros(k)
                for z in Zs:
                    if len(z) == 0:
                        continue
                    a = ((z[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
                    np.add.at(S, a, z); N += np.bincount(a, minlength=k)
                S = S + noise(S.shape); N = N + noise(N.shape); nq[c] += 1
                Nc = np.maximum(N, 1.0) if dp_sigma > 0 else np.maximum(N, 1)
                newC = np.where(N[:, None] > (0.5 if dp_sigma > 0 else 0), S / Nc[:, None], C)
                if np.allclose(newC, C):
                    break
                C = newC
            tot, cnt = 0.0, 0
            for z in Zs:
                if len(z) == 0:
                    continue
                d = np.sqrt(((z[:, None, :] - C[None]) ** 2).sum(-1))
                ds = np.sort(d, 1)
                a_, b_ = ds[:, 0], ds[:, 1]
                tot += float(np.sum((b_ - a_) / np.maximum(np.maximum(a_, b_), 1e-12))); cnt += len(z)
            if dp_sigma > 0:
                tot += float(noise(())); cnt = max(cnt + float(noise(())), 1.0); nq[c] += 1
            sc = tot / cnt
            if dp_sigma > 0:   # final per-centroid counts with the chosen centroids, released once more
                N = np.zeros(k)
                for z in Zs:
                    if len(z):
                        N += np.bincount(((z[:, None, :] - C[None]) ** 2).sum(-1).argmin(1), minlength=k)
                N = N + noise(N.shape); nq[c] += 1
            if best is None or sc > best[0]:
                best = (sc, C, N)
        sils[c], cent_by_class[c], N = best
        for l in range(len(N)):
            sizes[(c, l)] = int(N[l]) if dp_sigma == 0 else float(max(N[l], 1.0))
        powers[c] = 1 if sils[c] >= sil_threshold else high_power
    out = []
    for p, v in zip(P, Y):
        lab = np.zeros(len(v), int)
        for c in range(K):
            m = v == c
            if m.any():
                lab[m] = ((p[m][:, None, :] - cent_by_class[c][None]) ** 2).sum(-1).argmin(1)
        w = np.array([1.0 / max(sizes[(int(c), int(l))], 1) ** powers[int(c)] for c, l in zip(v, lab)])
        out.append((w, lab))
    cls_mass = {c: sum(sizes[(c, l)] / max(sizes[(c, l)], 1) ** powers[c]
                       for (cc, l) in sizes if cc == c) for c in range(K)}
    ws = [np.array([wi / cls_mass[int(c)] for wi, c in zip(w, v)]) for (w, _), v in zip(out, Y)]
    return ws, dict(labels=[lab for _, lab in out], sizes=sizes, powers=powers, sil=sils, n_queries=nq)


B.fed_spare_weights = fed_spare_weights


def _infer(spare, model, X, y, s, parts, seed, spare_kw):
    """Sampling weights per client for spare in {client, federated, oracle}; returns (weights list, info)."""
    ys = [y[p].numpy() for p in parts]
    if spare == "oracle":
        return oracle_weights(ys, [s[p].numpy() for p in parts]), {}
    probs = [predict(model, X[p], probs=True).numpy() for p in parts]
    if spare == "client":
        return [B.spare_weights(pr, yy, seed=seed, **(spare_kw or {}))[0] for pr, yy in zip(probs, ys)], {}
    ws, inf = fed_spare_weights(probs, ys, seed=seed, **(spare_kw or {}))
    info = dict(powers=inf["powers"], sizes={str(k): v for k, v in inf["sizes"].items()}, n_queries=inf["n_queries"])
    labs = np.concatenate(inf["labels"]); yy = np.concatenate(ys); ss = np.concatenate([s[p].numpy() for p in parts])
    info["purity"] = {str(k): v for k, v in B.cluster_purity(
        np.array([c * 10 + l for c, l in zip(yy, labs)]), yy, ss).items()}
    return ws, info


# ---------------------------------------------------------------------------------------------------- centralized
def central2(data, method="erm", epochs=50, lr=1e-3, wd=1e-2, momentum=0.9, bs=32, seed=0, infer_epochs=1,
             infer_lr=1e-3, infer_wd=1e-2, eta_q=0.01, progress=None):
    """erm / spare: identical to fl_spuco.central. oracle: SPARE's training with true-group weights.
    groupdro: online GroupDRO (Sagawa et al. 2020) with true groups, uniform sampling,
    q_g <- q_g * exp(eta_q * loss_g), loss = sum_g q_g * loss_g."""
    tr, va, te = data["train"], data["val"], data["test"]
    X, y, s = tr
    gen = torch.Generator().manual_seed(seed)
    model = new_model(seed)
    weights, info = None, {}
    if method == "spare":
        opt = torch.optim.SGD(model.parameters(), lr=infer_lr, weight_decay=infer_wd, momentum=momentum)
        B.sgd_train(model, X, y, lr=infer_lr, bs=bs, epochs=infer_epochs, gen=gen, opt=opt)
        w, inf = B.spare_weights(predict(model, X, probs=True).numpy(), y.numpy(), seed=seed)
        weights = torch.tensor(w, dtype=torch.float)
        info = dict(powers=inf["powers"], sil={c: float(v) for c, v in inf["sil"].items()})
    elif method == "oracle":
        weights = torch.tensor(oracle_weights([y.numpy()], [s.numpy()])[0], dtype=torch.float)
    opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=momentum)
    G = K * K
    gid = y * K + s
    q = torch.ones(G) / G
    best, hist = None, []
    for e in range(epochs):
        if method == "groupdro":
            model.train()
            order = torch.randperm(len(y), generator=gen)
            for b in range(0, len(y), bs):
                idx = order[b:b + bs]
                l = Fn.cross_entropy(model(X[idx]), y[idx], reduction="none")
                g = gid[idx]
                gl = torch.zeros(G).index_add_(0, g, l)
                gc = torch.bincount(g, minlength=G).float()
                gm = gl / gc.clamp(min=1)
                q = q * torch.exp(eta_q * gm.detach()); q = q / q.sum()
                opt.zero_grad(); (q * gm).sum().backward(); opt.step()
        else:
            B.sgd_train(model, X, y, lr=lr, bs=bs, epochs=1, weights=weights, gen=gen, opt=opt)
        v = evaluate(model, va)
        hist.append((e, v["wga"], v["balanced"]))
        if best is None or v["wga"] > best[0]:
            best = (v["wga"], e, get_vec(model))
        if progress:
            progress((e + 1) / epochs)
    set_vec(model, best[2])
    res = evaluate(model, te, tr)
    res.update(best_epoch=best[1], best_val_wga=best[0], val_hist=hist, **info)
    return dict(selected=res, final=res)


# -------------------------------------------------------------------------------------------------------- FedAvg
def fedavg2(data, parts, rounds, *, local_epochs=1, lr=1e-2, wd=1e-2, momentum=0.0, bs=32, frac=1.0,
            part_prob=None, agg="mean", au_cutoff=50, spare=None, spare_round=1, eval_every=5, seed=0,
            spare_kw=None, loss="ce", cvar_alpha=0.2, progress=None):
    """Identical to fl_spuco.fedavg for part_prob=None, agg='mean', loss='ce' (spare None/client/federated).
    part_prob: per-client participation probability each round (unknown to the server).
    agg='mean' : w <- sum_{k in S} A_k w_k / sum_{k in S} A_k                       (plain FedAvg over participants)
    agg='fedau': w <- w + sum_{k in S} q_k * omega_k * (w_k - w),  q_k = A_k / sum_all A    (FedAU, Wang & Ji 2024)
                 omega_k = running mean of client k's participation intervals, each capped at au_cutoff rounds.
    A_k = n_k, or client k's federated-SPARE mass once SPARE is on."""
    tr = data["train"]
    X, y, s = tr
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = new_model(seed)
    w_glob = get_vec(model)
    n_cl = len(parts)
    sw = [None] * n_cl
    A = np.array([len(p) for p in parts], float)
    last, isum, icnt = np.zeros(n_cl), np.zeros(n_cl), np.zeros(n_cl)
    hist, info = [], {}
    for r in range(1, rounds + 1):
        if spare and r == spare_round + 1:
            set_vec(model, w_glob)
            ws, info = _infer(spare, model, X, y, s, parts, seed, spare_kw)
            if spare in ("federated", "oracle"):
                A = np.array([w.sum() for w in ws])
            sw = [torch.tensor(w, dtype=torch.float) for w in ws]
        if part_prob is None:
            chosen = rng.choice(n_cl, max(1, int(round(frac * n_cl))), replace=False)
        else:
            chosen = np.where(rng.random(n_cl) < np.asarray(part_prob))[0]
        for k in range(n_cl):   # FedAU interval estimates
            if k in chosen:
                isum[k] += min(r - last[k], au_cutoff); icnt[k] += 1; last[k] = r
            elif r - last[k] >= au_cutoff:
                isum[k] += au_cutoff; icnt[k] += 1; last[k] = r
        if len(chosen):
            acc, tot = torch.zeros_like(w_glob), 0.0
            upd = torch.zeros_like(w_glob)
            for k in chosen:
                set_vec(model, w_glob)
                p = parts[k]
                local_train(model, X[p], y[p], lr=lr, wd=wd, momentum=momentum, bs=bs, epochs=local_epochs,
                            weights=sw[k], gen=gen, loss=loss, cvar_alpha=cvar_alpha)
                wk = get_vec(model)
                if agg == "fedau":
                    om = isum[k] / icnt[k] if icnt[k] else 1.0
                    upd += (A[k] / A.sum()) * om * (wk - w_glob)
                else:
                    acc += A[k] * wk; tot += A[k]
            w_glob = w_glob + upd if agg == "fedau" else acc / tot
        if r % eval_every == 0 or r == rounds:
            set_vec(model, w_glob)
            _eval_point(model, data, hist, r)
            if progress:
                progress(r / rounds)
    out = dict(hist=hist, **_summary(hist), **info)
    if part_prob is not None:
        out["fedau_omega"] = (isum / np.maximum(icnt, 1)).tolist()
    return out


# ---------------------------------------------------------------------------------------------- asynchronous FL
def async2(data, parts, horizon, *, slow=(), slow_factor=5.0, agg="fedasync", alpha=0.5, local_epochs=1,
           local_steps=None, lr=1e-2, wd=1e-2, momentum=0.0, bs=32, spare=None, spare_time=2.0, eval_every=5.0,
           seed=0, rate_correct=False, spare_kw=None, buffer=5, server_lr=1.0, loss="ce", cvar_alpha=0.2,
           delta_cap=4.0, progress=None):
    """Identical to fl_spuco.async_fl for agg in {fedasync, cache(= old 'ace')}, local_steps=None, loss='ce'.
    A fast client needs 1 time unit per local epoch (local_steps: that many steps take steps/steps_per_epoch units),
    a slow one slow_factor units, +-5% jitter. On each arrival of client k's model w_k (trained from w_0):
      fedasync     : w <- (1-a) w + a w_k,  a = min(0.9, alpha * lambda_k / sqrt(1 + staleness) [* rbar/r_k])
      cache        : w <- sum_j n_j lambda_j w_j^last / sum_j n_j lambda_j      (ours: group-weighted cache)
      cache_size   : the same with weights n_j only            (size-weighted cache, no group weights)
      cache_uniform: the same with equal weights               (original ACE: every client counts the same)
      fedbuff      : buffer B updates, then w <- w + eta * sum_i c_i (w_i - w_0,i) / B, c_i = lambda_k/sqrt(1+tau_i)
      fsw          : FedBuff with c_i multiplied by f_k = 1 + (mean staleness of k), renormalised to mean 1 within
                     the buffer (FedStaleWeight-style: clients that are usually stale get more weight).
                     Both buffered rules cap c_i / B at 0.9. (Dec 7: two earlier fsw versions diverged with SPARE.)
      delta        : w <- w + beta (w_k - w_0), beta = min(delta_cap, eta * lambda_k [* rbar/r_k])  (Hogwild-style;
                     use eta = 1/number of workers: at eta = 1 ten stale dense steps act like a 10x learning rate)
    rate_correct multiplies the coefficient by rbar/r_k (mean update rate over client k's rate).
    Logs counts u_k, rho_eff (counts) and rho_eff_w (share of the server model x minority share of training data)."""
    tr = data["train"]
    X, y, s = tr
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = new_model(seed)
    w = get_vec(model); version = 0
    n_cl = len(parts)
    size = np.array([len(p) for p in parts], float)
    Xp, yp = [X[p] for p in parts], [y[p] for p in parts]   # sliced once (one-step updates made this the bottleneck)
    spe = np.array([math.ceil(len(p) / bs) for p in parts], float)       # steps per local epoch
    unit = np.ones(n_cl) if local_steps is None else local_steps / spe   # time units per update at speed 1
    dur = np.array([slow_factor if k in slow else 1.0 for k in range(n_cl)]) * unit
    events = [(dur[k] * (1 + 0.05 * rng.random()), k, 0, w.clone()) for k in range(n_cl)]
    sw = [None] * n_cl; mass = np.ones(n_cl)
    cache = [w.clone() for _ in range(n_cl)]
    arrived = np.zeros(n_cl, bool)
    counts = np.zeros(n_cl, int)
    m_k, n_k = minority_counts(tr, parts)
    M = m_k / n_k                       # minority share of each client's training distribution
    share = np.zeros(n_cl)              # each client's share of the current server model (convex aggregators)
    share_int = np.zeros(n_cl)          # time integral of share after t0
    coef = np.zeros(n_cl)               # applied update mass after t0
    t0 = spare_time if spare else 0.0
    t_prev = t0
    stale_sum, stale_n = np.zeros(n_cl), np.zeros(n_cl)
    buf = []
    done_spare = spare is None
    hist, next_eval, info = [], eval_every, {}
    while True:
        events.sort(key=lambda e: e[0])
        t, k, v0, w0 = events.pop(0)
        while next_eval <= min(t, horizon) + 1e-9:
            set_vec(model, w); _eval_point(model, data, hist, next_eval)
            if progress:
                progress(next_eval / horizon)
            next_eval += eval_every
        tc = min(t, horizon)
        if tc > t_prev:
            share_int += share * (tc - t_prev); t_prev = tc
        if t > horizon:
            break
        if not done_spare and t >= spare_time:
            set_vec(model, w)
            ws, info = _infer(spare, model, X, y, s, parts, seed, spare_kw)
            if spare in ("federated", "oracle"):
                m = np.array([x.sum() for x in ws]); mass = m / m.mean()
            sw = [torch.tensor(x, dtype=torch.float) for x in ws]
            M = np.array([x[(y[p] != s[p]).numpy()].sum() / x.sum() for x, p in zip(ws, parts)])
            done_spare = True
        set_vec(model, w0)
        local_train(model, Xp[k], yp[k], lr=lr, wd=wd, momentum=momentum, bs=bs, epochs=local_epochs,
                    steps=local_steps, weights=sw[k], gen=gen, loss=loss, cvar_alpha=cvar_alpha)
        wk = get_vec(model)
        counts[k] += 1
        arrived[k] = True
        after = t >= t0
        rate = counts / max(t, 1e-9)
        rfac = rate.mean() / max(rate[k], 1e-9) if rate_correct else 1.0
        if agg in ("cache", "ace", "cache_size", "cache_uniform"):
            cache[k] = wk
            wt = size * mass if agg in ("cache", "ace") else (size if agg == "cache_size" else np.ones(n_cl))
            pi = wt / wt.sum()
            w = sum(float(a) * c for a, c in zip(pi, cache))
            share = pi * arrived
            version += 1
        elif agg == "fedasync":
            a = alpha * mass[k] / math.sqrt(1 + (version - v0))
            if rate_correct:
                a *= rfac
            a = min(0.9, a)
            w = (1 - a) * w + a * wk
            share = (1 - a) * share; share[k] += a
            if after:
                coef[k] += a
            version += 1
        elif agg == "delta":
            beta = min(delta_cap, server_lr * mass[k] * rfac)
            w = w + beta * (wk - w0)
            if after:
                coef[k] += beta
            version += 1
        elif agg in ("fedbuff", "fsw"):
            tau = version - v0
            stale_sum[k] += tau; stale_n[k] += 1
            c = mass[k] / math.sqrt(1 + tau)
            buf.append([k, c * rfac, wk - w0, 1 + stale_sum[k] / stale_n[k]])
            if len(buf) >= buffer:
                norm = len(buf)
                if agg == "fsw":   # fairness factors (1 + mean staleness of k), renormalised to mean 1 in the buffer
                    fsum = sum(x[3] for x in buf)
                    for x in buf:
                        x[1] *= x[3] * norm / fsum
                for x in buf:      # never apply more than 0.9 of one update (as FedAsync's cap)
                    x[1] = min(x[1], 0.9 * norm)
                w = w + server_lr * sum(ci * d for _, ci, d, _ in buf) / norm
                if after:
                    for kk, ci, _, _ in buf:
                        coef[kk] += server_lr * ci / norm
                buf = []
                version += 1
        else:
            raise ValueError(agg)
        events.append((t + dur[k] * (1 + 0.05 * rng.random()), k, version, w.clone()))
    om = share_int if agg in ("cache", "ace", "cache_size", "cache_uniform", "fedasync") else coef
    rho_w = float(1 - (om * M).sum() / om.sum()) if om.sum() > 0 else float("nan")
    eff_minority = float((counts * m_k).sum() / (counts * n_k).sum())
    return dict(hist=hist, **_summary(hist), counts=counts.tolist(), eff_minority_share=eff_minority,
                eff_spurious_corr=1 - eff_minority, rho_eff_w=rho_w, omega=(om / max(om.sum(), 1e-12)).tolist(),
                M=M.tolist(), lam=mass.tolist(), coef_mass=coef.tolist(), **info)
