"""Event-driven asynchronous FL simulator with federated SPARE and slow-client coresets (v2).

Defaults follow the teammate's protocol (github.com/NeoSPQR404/260D-Final-Project, "SpuCo Federated Learning"):
  * clients train 1 local epoch of plain SGD (lr 0.05, no momentum, wd 1e-2, batch 32), with SPARE sampling
    weights (draw n_k indices with replacement) once SPARE is on;
  * clock: a fast client needs 1 time unit per full local epoch, a slow one `slow_factor` units (+-5% jitter);
  * FedAsync mixing  theta <- (1-a) theta + a theta_k,  a = min(cap, alpha * lambda_k / sqrt(1+staleness)),
    lambda_k = A_k / mean(A) (client's federated-SPARE mass), 1 before SPARE;
  * rate correction multiplies a by mean(r)/r_k (r_k = u_k / t) before the cap;
  * group-weighted cache (ACE-style): theta = sum_k n_k lambda_k theta_k^last / sum_k n_k lambda_k;
  * federated SPARE from the current server model at time `spare_time` (3); training continues;
  * a client trains from the model it downloaded; its local training is computed when its update arrives.

Extensions (this project):
  * slow-client policies: subset of fraction p (random / CRAIG / EPIC / GC-FL / stratified random / oracle) or
    "fewer_steps" (p * n_k samples per round drawn from full local data). A round on m samples costs m / n_k
    of a full epoch, so p = 1/slow_factor equalises round times;
  * selection cost is charged to the slow client's clock: forward pass over local data (1/3 of a training
    sample-step per example) + greedy wall time converted with a calibrated seconds-per-sample constant;
  * `--clock samples` charges time per processed sample instead of per epoch; `--comm` adds a fixed
    communication time per round (default 0: compute-only timing);
  * weighted rho_eff uses the CRAIG/subset mass (gamma) of the data actually trained on.
"""
import heapq
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p

from data import NUM_CLASSES, NUM_GROUPS
from models import LeNet
from train import evaluate, predict
from spare import federated_kmeans, assign_to_centroids, infer_clusters
from selection.methods import METHODS

POLICY_TO_METHOD = {"random": "random", "craig": "craig", "epic": "epic", "gcfl": "gcfl_equal",
                    "strat_random": "strat_random_equal", "oracle_gcfl": "oracle_gcfl"}


def partition(tr, n_clients, minority_clients, seed):
    """Concentrated split: majority examples spread evenly, every minority example on `minority_clients`."""
    rng = np.random.default_rng(seed)
    y, s = tr["y"].cpu().numpy(), tr["s"].cpu().numpy()
    mino = rng.permutation(np.where(s != y)[0])
    maj = rng.permutation(np.where(s == y)[0])
    parts = [list(maj[k::n_clients]) for k in range(n_clients)]
    for j, i in enumerate(mino):
        parts[minority_clients[j % len(minority_clients)]].append(i)
    return [np.sort(np.array(p, dtype=np.int64)) for p in parts]


def set_params(model, w):
    v2p(w.clone(), model.parameters())  # copy: v2p makes the parameters views of the vector


def local_train(model, w0, Xf, y, order, lr, bs, momentum, wd, loss_scale=1.0):
    set_params(model, w0)
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=wd)
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        loss = F.cross_entropy(model(Xf[b]), y[b])
        if loss_scale != 1.0:
            loss = loss * loss_scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return p2v(model.parameters()).detach().clone()


def grad_at(model, w, Xf, y, idx, weights, chunk=2048):
    """Gradient of sum_i weights_i CE_i / sum_i weights_i at w."""
    set_params(model, w)
    model.train()
    model.zero_grad(set_to_none=True)
    wt = weights / weights.sum()
    for i in range(0, len(idx), chunk):
        b = idx[i:i + chunk]
        (F.cross_entropy(model(Xf[b]), y[b], reduction="none") * wt[i:i + chunk]).sum().backward()
    return torch.cat([p.grad.flatten() for p in model.parameters()]).clone()


def cos(a, b):
    return float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-12))


class Sim:
    def __init__(self, D, a):
        self.D, self.a = D, a
        self.tr = D["train"]
        self.Xf, self.y = self.tr["Xf"], self.tr["y"]
        self.dev = self.Xf.device
        torch.manual_seed(a.seed)
        self.rng = np.random.default_rng(a.seed)
        self.gen = torch.Generator().manual_seed(a.seed)
        self.model = LeNet().to(self.dev)
        self.work = LeNet().to(self.dev)
        self.w = p2v(self.model.parameters()).detach().clone()
        K = a.n_clients
        self.minority_clients = [0, 1]
        # slow=minority: clients 0..n_slow-1 (which hold all minority data) are slow; slow=majority: last n_slow
        self.slow = set(range(a.n_slow)) if a.placement == "slow" else set(range(K - a.n_slow, K))
        self.parts = partition(self.tr, K, self.minority_clients, a.seed)
        self.n = np.array([len(p) for p in self.parts], float)
        self.minority = (self.tr["s"] != self.tr["y"]).cpu().numpy()
        self.m = np.array([self.minority[p].sum() for p in self.parts], float)
        self.speed = np.array([a.slow_factor if k in self.slow else 1.0 for k in range(K)])
        self.mean_fast_n = float(np.mean([self.n[k] for k in range(K) if k not in self.slow]))
        g = self.tr["g"].cpu().numpy()
        self.train_group_freq = np.bincount(g, minlength=NUM_GROUPS) / len(g)
        self.version = 0
        self.u = np.zeros(K)
        self.stale = []
        self.mw_num = self.mw_den = 0.0
        self.samples_trained = 0
        self.selection_time_units = 0.0
        self.selection_fwd_samples = 0
        self.hist, self.grad_log = [], []
        self.spare_w = None
        self.lam = np.ones(K)
        self.spare_t = None
        self.calibrate()

    # ------------------------------------------------------------------ helpers
    def calibrate(self):
        idx = torch.as_tensor(self.parts[-1][:2048], device=self.dev)
        t = time.time()
        local_train(self.work, self.w, self.Xf, self.y, idx, self.a.lr, self.a.bs, self.a.momentum, self.a.wd)
        self.sec_per_sample = (time.time() - t) / len(idx)

    def time_units(self, k, samples):
        """Simulated time for `samples` sample-steps on client k (unit = one full local epoch of a fast client)."""
        denom = self.n[k] if self.a.clock == "epochs" else self.mean_fast_n
        return self.speed[k] * samples / denom

    def eval_now(self, t):
        set_params(self.model, self.w)
        v = evaluate(self.model, self.D["val"])
        te = evaluate(self.model, self.D["test"])
        ga = np.array([x if x is not None else np.nan for x in te["group_acc"]], float)
        mino = [i for i in range(NUM_GROUPS) if i // 5 != i % 5]
        self.hist.append({"t": t, "val_wga": v["wga"], "test_wga": te["wga"], "test_avg": te["avg_acc"],
                          "test_min": te["min_acc"], "test_min_groupmean": float(np.nanmean(ga[mino])),
                          "test_avg_trainweighted": float(np.nansum(self.train_group_freq * ga)),
                          "test_group_acc": te["group_acc"]})

    # ------------------------------------------------------------------ federated SPARE
    def run_spare(self):
        a = self.a
        # snapshot: softmax of the current server model (teammate's protocol). trajectory (S2L-style, our E1 fix):
        # each client concatenates the softmax outputs of the server models it saw at the snapshot times
        # spare_time*j/J (j=1..J, the last one = current model), scaled by 1/sqrt(J) so distances stay on the
        # snapshot scale. Only per-centroid sums/counts leave a client, exactly as before.
        models = [self.w] if a.spare_features == "snapshot" else self.traj_w + [self.w]
        Z, Y = [], []
        for p in self.parts:
            pi = torch.as_tensor(p, device=self.dev)
            zs = []
            for wm in models:
                set_params(self.model, wm)
                zs.append(F.softmax(predict(self.model, self.Xf[pi]), 1).cpu().numpy().astype(np.float64))
            Z.append(np.concatenate(zs, 1) / np.sqrt(len(zs)))
            Y.append(self.y[pi].cpu().numpy())
        set_params(self.model, self.w)
        N = len(self.y)
        self.cluster = np.zeros(N, dtype=np.int64)
        self.power = np.ones(N)
        if a.group_inference == "federated":
            fk = federated_kmeans(Z, Y, k=a.spare_k, max_k=a.max_k, seed=a.seed)
            for k, p in enumerate(self.parts):
                cl, pw, sizes = assign_to_centroids(Z[k], Y[k], fk)
                self.cluster[p], self.power[p] = cl, pw
            self.cluster_sizes = sizes
            self.spare_info = {"k": fk["k"], "sil": fk["sil"], "power": fk["power"]}
        else:  # client-local SPARE
            off = 0
            for k, p in enumerate(self.parts):
                r = infer_clusters(torch.as_tensor(Z[k]), torch.as_tensor(Y[k]), max_k=a.max_k, seed=a.seed)
                self.cluster[p] = r["cluster"].numpy() + off
                self.power[p] = r["power"].numpy()
                off = self.cluster[p].max() + 1
            self.cluster_sizes = np.bincount(self.cluster)
            self.spare_info = {}
        w = 1.0 / np.maximum(self.cluster_sizes[self.cluster], 1) ** self.power
        y = self.y.cpu().numpy()
        if a.class_norm:  # every class gets total weight 1 (computed from global counts only)
            for c in range(NUM_CLASSES):
                w[y == c] /= w[y == c].sum()
        self.spare_w = w
        A = np.array([w[p].sum() for p in self.parts])
        self.lam = A / A.mean() if a.mass_weighting else np.ones(a.n_clients)
        g = self.tr["g"].cpu().numpy()
        tab = np.zeros((self.cluster.max() + 1, NUM_GROUPS))
        np.add.at(tab, (self.cluster, g), 1)
        self.spare_info["purity"] = float(tab.max(1).sum() / N)
        # minority recall: share of true minority examples whose inferred cluster is majority-minority
        maj = tab.argmax(1)
        min_cluster = (maj // NUM_CLASSES) != (maj % NUM_CLASSES)
        self.spare_info["minority_recall"] = float(min_cluster[self.cluster][self.minority].mean())
        self.spare_info["n_feature_snapshots"] = len(models)

    # ------------------------------------------------------------------ client side
    def select(self, k, w0):
        a = self.a
        p = self.parts[k]
        pi = torch.as_tensor(p, device=self.dev)
        set_params(self.work, w0)
        probs = F.softmax(predict(self.work, self.Xf[pi]), 1).cpu().numpy()
        y = self.y[pi].cpu().numpy()
        ctx = {"feat": (probs - np.eye(NUM_CLASSES)[y]).astype(np.float32), "probs": probs, "y": y,
               "g": self.tr["g"][pi].cpu().numpy(), "minority": self.minority[p],
               "cluster": self.cluster[p], "power": self.power[p], "cluster_sizes": self.cluster_sizes}
        t1 = time.time()
        o = METHODS[POLICY_TO_METHOD[a.slow_policy]](ctx, a.coreset_frac, seed=a.seed + 7 * k + 1000 * int(self.u[k]))
        t_greedy = time.time() - t1
        idx = p[o["idx"]]
        gamma = np.asarray(o["gamma"], float)
        if a.slow_policy == "oracle_gcfl":
            w = np.asarray(o["weights"], float)
        else:  # subset mass x class-normalised SPARE weight of the represented cell
            w = gamma * self.spare_w[idx]
        # Only model-dependent policies need a fresh forward pass (gradient features). Random and stratified random
        # use the cluster ids fixed at SPARE time, so they are charged only their (tiny) selection wall time.
        needs_fwd = a.slow_policy in ("craig", "epic", "gcfl", "oracle_gcfl")
        fwd = len(p) / 3.0 if needs_fwd else 0.0
        cost = self.time_units(k, fwd + t_greedy / self.sec_per_sample)
        self.selection_time_units += cost
        self.selection_fwd_samples += len(p) if needs_fwd else 0
        return {"idx": idx, "w": w, "gamma": gamma, "cost": cost, "t_greedy": t_greedy}

    def pull(self, k, t):
        """Client k downloads the current model at time t; returns (arrival time, job)."""
        a = self.a
        st = self.state[k]
        job = {"w0": self.w.clone(), "ver": self.version, "sel": None, "n_samp": len(self.parts[k])}
        cost = 0.0
        main = self.spare_w is not None or not a.use_spare
        if k in self.slow and main and a.slow_policy in POLICY_TO_METHOD:
            if st.get("sel") is None or (a.reselect_every > 0 and st["since"] >= a.reselect_every):
                st["sel"] = self.select(k, job["w0"])
                st["since"] = 0
                cost = st["sel"]["cost"]
            st["since"] += 1
            job["sel"] = st["sel"]
            job["n_samp"] = len(st["sel"]["idx"])
        elif k in self.slow and main and a.slow_policy == "fewer_steps":
            job["n_samp"] = int(round(a.coreset_frac * len(self.parts[k])))
        dur = (self.time_units(k, job["n_samp"]) + cost) * (1 + a.jitter * self.rng.random()) + a.comm
        return t + dur, job

    def train_job(self, k, job, t):
        a = self.a
        p = self.parts[k]
        if job["sel"] is not None:
            idx, wts = job["sel"]["idx"], job["sel"]["w"]
            gm = job["sel"]["gamma"]
            mn, nn = float(gm[self.minority[idx]].sum()), float(gm.sum())
        else:
            idx = p
            wts = self.spare_w[p] if self.spare_w is not None else None
            mn, nn = float(self.m[k]), float(self.n[k])
        n_samp = job["n_samp"]
        if wts is None:
            perm = torch.randperm(len(idx), generator=self.gen)[:n_samp]
        else:
            prob = torch.as_tensor(wts / wts.sum(), dtype=torch.float)
            perm = torch.multinomial(prob, n_samp, replacement=True, generator=self.gen)
        order = torch.as_tensor(idx, device=self.dev)[perm.to(self.dev)]
        scale = len(p) / n_samp if (a.coreset_loss_scale and n_samp < len(p)) else 1.0
        wk = local_train(self.work, job["w0"], self.Xf, self.y, order, a.lr, a.bs, a.momentum, a.wd, scale)
        self.samples_trained += n_samp
        if a.log_grad and k in self.slow and self.spare_w is not None:
            pi = torch.as_tensor(p, device=self.dev)
            G = grad_at(self.work, job["w0"], self.Xf, self.y, pi,
                        torch.as_tensor(self.spare_w[p], dtype=torch.float, device=self.dev))
            Gs = grad_at(self.work, job["w0"], self.Xf, self.y, order, torch.ones(len(order), device=self.dev))
            d = -(wk - job["w0"])
            self.grad_log.append({"client": k, "t": t, "cos_sample_grad": cos(Gs, G),
                                  "relerr_sample_grad": float((Gs - G).norm() / (G.norm() + 1e-12)),
                                  "cos_update_dir": cos(d, G),
                                  "dist_unit_update_dir": float((d / (d.norm() + 1e-12) - G / G.norm()).norm()),
                                  "update_norm": float(d.norm())})
        return wk, mn, nn

    # ------------------------------------------------------------------ server side
    def apply(self, k, wk, ver, t):
        a = self.a
        self.u[k] += 1
        s = self.version - ver
        self.stale.append(s)
        if a.server == "cache":
            self.cache[k] = wk
            wt = self.n * self.lam
            wt = torch.as_tensor(wt / wt.sum(), dtype=torch.float, device=self.dev)
            self.w = (torch.stack(self.cache) * wt[:, None]).sum(0)
        else:
            al = a.alpha * self.lam[k] / (1 + s) ** a.staleness_exp
            if a.server == "rate":
                r = self.u / max(t, 1e-9)
                al *= r.mean() / max(r[k], 1e-9)
            al = min(a.mix_cap, al)
            self.w = (1 - al) * self.w + al * wk
        self.version += 1

    def run(self):
        a = self.a
        K = a.n_clients
        self.state = [dict() for _ in range(K)]
        self.cache = [self.w.clone() for _ in range(K)]
        self.traj_w = []
        q = []
        seq = 0
        for k in range(K):
            tt, job = self.pull(k, 0.0)
            heapq.heappush(q, (tt, seq, k, job))
            seq += 1
        next_eval = a.eval_every
        while q:
            t, _, k, job = heapq.heappop(q)
            while next_eval <= min(t, a.horizon) + 1e-9:
                self.eval_now(next_eval)
                next_eval += a.eval_every
            if t > a.horizon:
                break
            while (a.use_spare and self.spare_w is None and a.spare_features == "trajectory"
                   and len(self.traj_w) < a.traj_points - 1
                   and t >= a.spare_time * (len(self.traj_w) + 1) / a.traj_points):
                self.traj_w.append(self.w.clone())  # server model at time ~ spare_time*j/J
            if a.use_spare and self.spare_w is None and t >= a.spare_time:
                self.run_spare()
                self.spare_t = t
            wk, mn, nn = self.train_job(k, job, t)
            self.mw_num += mn
            self.mw_den += nn
            self.apply(k, wk, job["ver"], t)
            tt, job2 = self.pull(k, t)
            heapq.heappush(q, (tt, seq, k, job2))
            seq += 1
        hist = self.hist
        sign = 1 if a.tie == "latest" else -1
        bi = max(range(len(hist)), key=lambda i: (hist[i]["val_wga"], sign * i))
        best = hist[bi]
        u = self.u
        res = {"test_wga": best["test_wga"], "test_avg_acc": best["test_avg"], "test_min_acc": best["test_min"],
               "test_min_groupmean": best["test_min_groupmean"],
               "test_avg_trainweighted": best["test_avg_trainweighted"],
               "val_wga": best["val_wga"], "time_to_best": best["t"], "test_group_acc": best["test_group_acc"],
               "final_test_wga": hist[-1]["test_wga"], "final_test_min": hist[-1]["test_min"],
               "rho_eff_raw": float(1 - (u * self.m).sum() / (u * self.n).sum()),
               "rho_eff_weighted": float(1 - self.mw_num / max(self.mw_den, 1e-9)),
               "updates_per_client": u.astype(int).tolist(), "slow_clients": sorted(self.slow),
               "mean_staleness": float(np.mean(self.stale)),
               "samples_trained": int(self.samples_trained),
               "selection_time_units": float(self.selection_time_units),
               "selection_fwd_samples": int(self.selection_fwd_samples),
               "sec_per_sample": self.sec_per_sample, "spare_time_actual": self.spare_t,
               "client_sizes": self.n.astype(int).tolist(), "client_minority": self.m.astype(int).tolist(),
               "lambda": self.lam.round(4).tolist(), "spare_info": getattr(self, "spare_info", {}),
               "history": [{k: v for k, v in h.items() if k != "test_group_acc"} for h in hist]}
        if self.grad_log:
            for key in ["cos_sample_grad", "relerr_sample_grad", "cos_update_dir", "dist_unit_update_dir",
                        "update_norm"]:
                res["grad_" + key] = float(np.mean([x[key] for x in self.grad_log]))
        return res
