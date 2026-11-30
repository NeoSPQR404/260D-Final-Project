"""Event-driven asynchronous FL simulator (FedAsync-style) with federated SPARE and slow-client coresets.

Simulated clock (unit = cost of one SGD sample-step on a fast client):
  round time_k = speed_k * (n_train_samples_this_round + selection_cost) + comm_time
  speed_k = slow_factor for slow clients (0..n_slow-1), 1 otherwise.
  selection_cost = forward pass over all local data (1/3 unit per sample, standard fwd ~ 1/3 of fwd+bwd)
                 + greedy wall-time converted to units with a calibrated seconds-per-unit constant.
  comm_time = --comm (default 0: compute-only timing assumption).
A client pulls the current global model, trains, and its update is applied when its round finishes;
staleness = #server versions between pull and apply. Training of a round is computed eagerly at round
start (it only depends on the pulled model), which is exact for this protocol.

Phases: (1) warm-up: async ERM for --warmup_rounds fast-round units; (2) federated SPARE (per-class
federated k-means on the global model's softmax outputs; clients only send per-centroid sums/counts);
(3) main async training with SPARE upsampling (1/|global cluster|^p) and the slow-client policy.
"""
import heapq
import math
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector as p2v, vector_to_parameters as v2p

from data import NUM_CLASSES
from models import LeNet
from train import evaluate, predict
from spare import federated_kmeans, assign_to_centroids
from selection.methods import METHODS

POLICY_TO_METHOD = {"random": "random", "craig": "craig", "epic": "epic", "gcfl": "gcfl_equal",
                    "strat_random": "strat_random_equal", "oracle_gcfl": "oracle_gcfl"}


def partition(tr, n_clients, minority_clients, seed):
    rng = np.random.RandomState(seed)
    minority = (tr["s"] != tr["y"]).cpu().numpy()
    maj = rng.permutation(np.where(~minority)[0])
    mino = rng.permutation(np.where(minority)[0])
    parts = [list(x) for x in np.array_split(maj, n_clients)]
    for j, k in enumerate(minority_clients):
        parts[k] += list(np.array_split(mino, len(minority_clients))[j])
    return [np.sort(np.array(p, dtype=np.int64)) for p in parts]


def local_train(model, w_start, Xf, y, order, lr, bs, loss_scale=1.0):
    v2p(w_start.clone(), model.parameters())  # copy: v2p makes params views of the vector
    model.train()
    opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=5e-4)
    for i in range(0, len(order), bs):
        b = order[i:i + bs]
        loss = F.cross_entropy(model(Xf[b]), y[b]) * loss_scale
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return p2v(model.parameters()).detach().clone()


def full_grad(model, w, Xf, y, idx, weights, chunk=2048):
    """Gradient of sum_i weights_i * CE_i / sum weights at w (no step)."""
    v2p(w.clone(), model.parameters())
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
        np.random.seed(a.seed)
        self.gen = torch.Generator().manual_seed(a.seed)
        self.model = LeNet().to(self.dev)
        self.work = LeNet().to(self.dev)
        self.w = p2v(self.model.parameters()).detach().clone()
        K = a.n_clients
        mc = [0, 1] if a.placement == "slow" else [2, 3]
        self.minority_clients = mc
        self.parts = partition(self.tr, K, mc, a.seed)
        self.minority = (self.tr["s"] != self.tr["y"]).cpu().numpy()
        self.speed = [a.slow_factor if k < a.n_slow else 1.0 for k in range(K)]
        self.unit_round = float(np.mean([len(self.parts[k]) for k in range(a.n_slow, K)]))
        self.version = 0
        self.u = np.zeros(K, dtype=np.int64)
        self.stale = []
        self.rho_num_raw = self.rho_den_raw = self.rho_num_w = self.rho_den_w = 0.0
        self.samples_trained = 0
        self.selection_units = 0.0
        self.selection_fwd_samples = 0
        self.hist = []
        self.grad_log = []
        self.spare = None  # per-example (global train index) upsampling weight
        self.q = np.ones(K)
        self.calibrate()

    # ---------------------------------------------------------------- utils
    def calibrate(self):
        """seconds of wall time per simulated unit (one SGD sample-step), to charge greedy time."""
        idx = torch.as_tensor(self.parts[-1][:2048], device=self.dev)
        t = time.time()
        local_train(self.work, self.w, self.Xf, self.y, idx, self.a.lr, self.a.bs)
        self.sec_per_unit = (time.time() - t) / len(idx)

    def eval_now(self, t):
        v2p(self.w.clone(), self.model.parameters())
        v = evaluate(self.model, self.D["val"])
        te = evaluate(self.model, self.D["test"])
        self.hist.append({"t": t / self.unit_round, "val_wga": v["wga"], "test_wga": te["wga"],
                          "test_avg": te["avg_acc"], "test_min": te["min_acc"], "test_group_acc": te["group_acc"]})

    # ---------------------------------------------------------------- federated SPARE
    def federated_spare(self):
        v2p(self.w.clone(), self.model.parameters())
        Z, Y = [], []
        for k, p in enumerate(self.parts):
            pi = torch.as_tensor(p, device=self.dev)
            Z.append(F.softmax(predict(self.model, self.Xf[pi]), 1).cpu().numpy().astype(np.float64))
            Y.append(self.y[pi].cpu().numpy())
        if self.a.group_inference == "federated":
            fk = federated_kmeans(Z, Y, k=self.a.spare_k, max_k=self.a.max_k, seed=self.a.seed)
            cl_all = np.zeros(len(self.y), dtype=np.int64)
            pw_all = np.ones(len(self.y))
            for k, p in enumerate(self.parts):
                cl, pw, sizes = assign_to_centroids(Z[k], Y[k], fk)
                cl_all[p], pw_all[p] = cl, pw
            self.cluster, self.power, self.cluster_sizes = cl_all, pw_all, sizes
            self.spare_info = {"k": fk["k"], "sil": fk["sil"], "power": fk["power"]}
            spare = 1.0 / np.maximum(sizes[cl_all], 1) ** pw_all
        else:  # client-local SPARE: each client clusters its own outputs
            from spare import infer_clusters
            spare = np.zeros(len(self.y))
            self.cluster = np.zeros(len(self.y), dtype=np.int64)
            self.power = np.ones(len(self.y))
            off = 0
            for k, p in enumerate(self.parts):
                r = infer_clusters(torch.as_tensor(Z[k]), torch.as_tensor(Y[k]), k=self.a.spare_k,
                                   max_k=self.a.max_k, seed=self.a.seed)
                cl = r["cluster"].numpy()
                self.cluster[p] = cl + off
                self.power[p] = r["power"].numpy()
                off += cl.max() + 1
            self.cluster_sizes = np.bincount(self.cluster)
            spare = 1.0 / self.cluster_sizes[self.cluster] ** self.power
            self.spare_info = {}
        self.spare = spare
        self.q = np.array([spare[p].sum() for p in self.parts])
        # inference cost: every client does one forward pass over local data (synchronous step)
        return max(self.speed[k] * len(p) / 3.0 for k, p in enumerate(self.parts))

    # ---------------------------------------------------------------- client round
    def select(self, k, w_start):
        """Slow-client coreset selection with the current global model. Returns (idx, weights, gamma, cost)."""
        a = self.a
        p = self.parts[k]
        pi = torch.as_tensor(p, device=self.dev)
        t0 = time.time()
        v2p(w_start.clone(), self.work.parameters())
        probs = F.softmax(predict(self.work, self.Xf[pi]), 1).cpu().numpy()
        y = self.y[pi].cpu().numpy()
        ctx = {"feat": (probs - np.eye(NUM_CLASSES)[y]).astype(np.float32), "probs": probs, "y": y,
               "g": self.tr["g"][pi].cpu().numpy(), "minority": self.minority[p]}
        if self.spare is not None:
            ctx.update(cluster=self.cluster[p], power=self.power[p], cluster_sizes=self.cluster_sizes)
            ctx["group_sizes"] = np.bincount(self.tr["g"].cpu().numpy(), minlength=25)
        else:
            ctx.update(cluster=np.zeros(len(p), dtype=np.int64), power=np.ones(len(p)),
                       cluster_sizes=np.array([1.0]))
        t_fwd = time.time() - t0
        t1 = time.time()
        o = METHODS[POLICY_TO_METHOD[a.slow_policy]](ctx, a.coreset_frac, seed=a.seed + k + 1000 * int(self.u[k]))
        t_greedy = time.time() - t1
        w = o["weights"]
        if self.spare is not None and a.slow_policy in ("random", "craig", "epic"):
            w = o["gamma"] * self.spare[p[o["idx"]]]  # CRAIG gamma x SPARE upsampling (global sizes)
        elif self.spare is None:
            w = o["gamma"]
        cost = len(p) / 3.0 + t_greedy / self.sec_per_unit
        self.selection_units += cost * self.speed[k]
        self.selection_fwd_samples += len(p)
        return p[o["idx"]], np.asarray(w, float), np.asarray(o["gamma"], float), cost

    def start_round(self, k, t):
        a = self.a
        st = self.state[k]
        w_start = self.w.clone()
        p = self.parts[k]
        sel_cost = 0.0
        slow = k < a.n_slow
        coreset = slow and a.slow_policy in POLICY_TO_METHOD and self.phase == "main"
        if coreset and (st.get("idx") is None or (a.reselect_every > 0 and st["since"] >= a.reselect_every)):
            st["idx"], st["w"], st["gamma"], sel_cost = self.select(k, w_start)
            st["since"] = 0
        base_w = self.spare[p] if (self.spare is not None and self.phase == "main") else np.ones(len(p))
        if coreset:
            idx, wts = st["idx"], st["w"]
            n_samp = len(idx)
            mn, nn = float(st["gamma"][self.minority[idx]].sum()), float(st["gamma"].sum())
            st["since"] += 1
        else:
            idx, wts = p, base_w
            n_samp = len(p)
            if slow and a.slow_policy == "fewer_steps" and self.phase == "main":
                n_samp = int(round(a.coreset_frac * len(p)))
            mn, nn = float(self.minority[p].sum()), float(len(p))
        prob = torch.as_tensor(wts / wts.sum(), dtype=torch.float)
        pick = torch.multinomial(prob, n_samp, replacement=True, generator=self.gen)
        order = torch.as_tensor(idx, device=self.dev)[pick.to(self.dev)]
        loss_scale = 1.0
        fewer = slow and a.slow_policy == "fewer_steps" and self.phase == "main"
        if (coreset or fewer) and a.coreset_loss_scale:
            loss_scale = len(p) / n_samp  # CRAIG-style step scaling: one pass ~ one full-data pass
        w_end = local_train(self.work, w_start, self.Xf, self.y, order, a.lr, a.bs, loss_scale)
        if slow and a.log_grad and self.phase == "main":
            pi = torch.as_tensor(p, device=self.dev)
            G = full_grad(self.work, w_start, self.Xf, self.y, pi, torch.as_tensor(base_w, dtype=torch.float,
                                                                                  device=self.dev))
            Gs = full_grad(self.work, w_start, self.Xf, self.y, order, torch.ones(len(order), device=self.dev))
            d = -(w_end - w_start)
            self.grad_log.append({"client": k, "t": t / self.unit_round, "cos_sample_grad": cos(Gs, G),
                                  "relerr_sample_grad": float((Gs - G).norm() / (G.norm() + 1e-12)),
                                  "cos_update_dir": cos(d, G),
                                  "dist_unit_update_dir": float((d / d.norm() - G / G.norm()).norm())})
        dur = self.speed[k] * (n_samp + sel_cost) + a.comm
        self.samples_trained += n_samp
        return {"w_end": w_end, "ver": self.version, "mn": mn, "nn": nn, "dur": dur}

    # ---------------------------------------------------------------- server
    def apply(self, k, res, t):
        a = self.a
        self.u[k] += 1
        s = self.version - res["ver"]
        self.stale.append(s)
        if self.phase == "main":
            self.rho_num_raw += float(self.minority[self.parts[k]].sum())
            self.rho_den_raw += float(len(self.parts[k]))
            self.rho_num_w += res["mn"]
            self.rho_den_w += res["nn"]
        alpha = a.alpha * ((1 + s) ** (-a.staleness_exp) if a.staleness_exp > 0 else 1.0)
        rule = a.server if self.phase == "main" else "plain"
        if rule == "plain":
            self.w = (1 - alpha) * self.w + alpha * res["w_end"]
        elif rule == "rate":
            tt = max(t, 1e-9)
            rates = (self.u_main + 1) / tt
            scale = (rates.mean() / rates[k]) * (self.q[k] / self.q.mean())
            al = min(alpha * scale, 1.0)
            self.w = (1 - al) * self.w + al * res["w_end"]
        elif rule == "cache":
            self.cache[k] = res["w_end"]
            qq = torch.as_tensor(self.q / self.q.sum(), dtype=torch.float, device=self.dev)
            self.w = (torch.stack(self.cache) * qq[:, None]).sum(0)
        if self.phase == "main":
            self.u_main[k] += 1
        self.version += 1

    def loop(self, t0, t_end, eval_dt=None):
        """Run async rounds from time t0 until t_end. All clients (re)start at t0 from the current global."""
        q = []
        for k in range(self.a.n_clients):
            r = self.start_round(k, t0)
            heapq.heappush(q, (t0 + r["dur"], k, r))
        next_eval = t0 if eval_dt else None
        while q:
            t, k, r = heapq.heappop(q)
            while next_eval is not None and next_eval <= min(t, t_end):
                self.eval_now(next_eval)
                next_eval += eval_dt
            if t > t_end:
                break
            self.apply(k, r, t)
            r2 = self.start_round(k, t)
            heapq.heappush(q, (t + r2["dur"], k, r2))
        if eval_dt and (not self.hist or self.hist[-1]["t"] < t_end / self.unit_round - 1e-9):
            self.eval_now(t_end)

    def run(self):
        a = self.a
        U = self.unit_round
        self.state = [dict() for _ in range(a.n_clients)]
        self.phase = "warmup"
        t = 0.0
        if a.warmup_rounds > 0:
            self.loop(0.0, a.warmup_rounds * U)
            t = a.warmup_rounds * U
        if a.use_spare:
            t += self.federated_spare()
        self.phase = "main"
        self.u_main = np.zeros(a.n_clients)
        self.cache = [self.w.clone() for _ in range(a.n_clients)]
        self.t_main0 = t
        self.loop(t, a.total_rounds * U, eval_dt=a.eval_every * U)
        best = max(self.hist, key=lambda h: h["val_wga"])  # first max = earliest best
        res = {"test_wga": best["test_wga"], "test_avg_acc": best["test_avg"], "test_min_acc": best["test_min"],
               "val_wga": best["val_wga"], "time_to_best": best["t"],
               "test_group_acc": best["test_group_acc"],
               "final_test_wga": self.hist[-1]["test_wga"],
               "rho_eff_raw": 1 - self.rho_num_raw / max(self.rho_den_raw, 1),
               "rho_eff_weighted": 1 - self.rho_num_w / max(self.rho_den_w, 1),
               "updates_per_client": self.u_main.astype(int).tolist(),
               "mean_staleness": float(np.mean(self.stale)) if self.stale else 0.0,
               "samples_trained": int(self.samples_trained),
               "selection_units": float(self.selection_units),
               "selection_fwd_samples": int(self.selection_fwd_samples),
               "sec_per_unit": self.sec_per_unit, "unit_round": U,
               "client_sizes": [len(p) for p in self.parts],
               "client_minority": [int(self.minority[p].sum()) for p in self.parts],
               "spare_info": getattr(self, "spare_info", {}),
               "history": [{k: v for k, v in h.items() if k != "test_group_acc"} for h in self.hist]}
        if self.grad_log:
            g = self.grad_log
            res["grad_cos_sample"] = float(np.mean([x["cos_sample_grad"] for x in g]))
            res["grad_relerr_sample"] = float(np.mean([x["relerr_sample_grad"] for x in g]))
            res["grad_cos_update"] = float(np.mean([x["cos_update_dir"] for x in g]))
            res["grad_dist_update"] = float(np.mean([x["dist_unit_update_dir"] for x in g]))
        return res
