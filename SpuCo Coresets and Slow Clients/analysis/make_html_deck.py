"""HTML slide deck for the subset-selection part of the group presentation.

Every number on the slides comes from results/ through the DATA dict below; the template
(slides/src/subset_deck.template.html) only places them (elements with data-k="path.to.value").

Usage: .venv/bin/python analysis/make_html_deck.py   -> slides/subset_selection_deck.html
"""
import base64
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def jl(p):
    with open(f"{ROOT}/{p}") as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


def r1(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 1)


def stat(s):
    s = pd.Series(s, dtype=float)
    return {"mean": r1(s.mean()), "sd": r1(s.std(ddof=1)) if len(s) > 1 else 0.0, "n": int(len(s)),
            "seeds": [r1(v) for v in s]}


D = {}

# ---------------------------------------------------------------- diagnostics (corr 0.95, 2-epoch warm-up, no training)
d = jl("results/taskA/diagnostics.jsonl")
dm = d[(d.tag == "main") & (d.budget == 0.05)]
D["base"] = r1(dm.minority_base_rate.mean() * 100)
D["diag_seeds"] = int(dm.seed.nunique())
diag = {}
for k in ["random", "craig", "epic", "gcfl_equal", "strat_random_equal", "random+spare", "oracle_gcfl"]:
    x = dm[dm.method == k]
    diag[k.replace("+", "_")] = {"kept": r1(x.minority_kept_frac.mean() * 100),
                                 "share": r1(x.minority_share_sel.mean() * 100),
                                 "mass_own": r1(x.minority_mass_gamma.mean() * 100),
                                 "mass_train": r1(x.minority_mass_weights.mean() * 100)}
D["diag"] = diag
c = dm[dm.method == "craig"]
D["craig"] = {"gamma_min": r1(c.mean_gamma_minority.mean()), "gamma_maj": r1(c.mean_gamma_majority.mean()),
              "singletons": r1(c.frac_minority_singletons.mean() * 100)}
e = jl("results/taskA/epic_filter.jsonl")
e = e[e.tag == "main"]
D["epic"] = {f"m{int(round(f * 100))}": {"share_dropped": r1(x.minority_share_of_dropped.mean() * 100),
                                          "min_removed": r1(x.frac_minority_dropped.mean() * 100),
                                          "data_dropped": r1(x.frac_data_dropped.mean() * 100)}
             for f, x in e.groupby("medoid_frac")}

# ---------------------------------------------------------------- training (equal-step protocol)
A = jl("results/taskA/train.jsonl")
A = A[A.protocol == "equal_step"]
R = jl("results/central_refs.jsonl")


def train(corr, budget, method, warmup=1):
    x = A[(A["corr"] == corr) & (A.budget == budget) & (A.method == method) & (A.warmup == warmup)].sort_values("seed")
    o = stat(x.test_wga)
    o["nmin"] = int(round(x.n_minority_sel.mean())) if len(x) else None
    o["minacc"] = r1(x.test_min_acc.mean())
    o["avg"] = r1(x.test_avg_acc.mean())
    return o


M99 = ["random+spare", "epic+spare", "craig+spare", "gcfl_equal", "strat_random_equal", "oracle_gcfl"]
D["t99"] = {m.replace("+", "_"): train(0.99, 0.05, m) for m in M99}
D["t99"]["epic_noSPARE"] = train(0.99, 0.05, "epic")
ref = R[(R["corr"] == 0.99) & (R.warmup == 1)].sort_values("seed")
D["t99"]["full_spare"] = stat(ref[ref.method == "spare"].test_wga)
D["t99"]["full_erm"] = stat(ref[ref.method == "erm"].test_wga)

# coverage scatter: every SPARE-weighted 5%/10% run at corr 0.99
sc = A[(A["corr"] == 0.99) & (A.warmup == 1) & A.method.isin(M99)]
D["scatter"] = [{"m": m.replace("+", "_"), "b": r1(b * 100), "x": int(n), "y": r1(w)}
                for m, b, n, w in zip(sc.method, sc.budget, sc.n_minority_sel, sc.test_wga)]

# tight budget (corr 0.95, 2%) and impure clusters (5-epoch warm-up)
M95 = ["random+spare", "craig+spare", "strat_random_equal", "gcfl_equal", "oracle_gcfl"]
D["t95"] = {m.replace("+", "_"): train(0.95, 0.02, m) for m in M95}
D["t95w5"] = {m: train(0.95, 0.02, m, warmup=5) for m in ["strat_random_equal", "gcfl_equal"]}
P = jl("results/taskA/purity.jsonl")
D["purity"] = {"w1": r1(P[P.tag == "warmup1"].minority_recall.mean() * 100),
               "w5": r1(P[P.tag == "c95_warmup5"].minority_recall.mean() * 100),
               "w5_purity": r1(P[P.tag == "c95_warmup5"].purity.mean() * 100)}

# ---------------------------------------------------------------- Task B: slow clients in async FL
B = jl("results/taskB/aligned.jsonl")


def brow(name):
    x = B[B.name == name]
    o = stat(x.test_wga)
    o["upd_slow"] = int(round(np.mean([np.mean([u[k] for k in s]) for u, s in zip(x.updates_per_client, x.slow_clients)])))
    o["upd_fast"] = int(round(np.mean([np.mean([u[k] for k in range(len(u)) if k not in s])
                                       for u, s in zip(x.updates_per_client, x.slow_clients)])))
    o["sel"] = r1(x.selection_time_units.mean())
    o["rho"] = round(float(x.rho_eff_weighted.mean()), 3)
    return o


names = {"control": "async+fedSPARE, slow=majority", "nofix": "async+fedSPARE, slow=minority",
         "rate": "+1/rate scaling", "cache": "+group-weighted cache", "fewer": "+fewer local steps (slow), scaled",
         "strat": "+strat. random (slow), scaled", "gcfl": "+GC-FL coreset (slow)", "epic": "+EPIC subset (slow)",
         "gcfl_cache": "+GC-FL coreset + cache"}
D["fl"] = {k: brow(v) for k, v in names.items()}


# ---------------------------------------------------------------- follow-up experiments (results/ext, slide 5)
X = jl("results/ext/train.jsonl")
X = X.drop_duplicates(["corr", "eta", "seed", "budget", "method", "grouping", "arch", "filter"], keep="last")


def xrow(**kw):
    q = X
    for k, v in kw.items():
        q = q[q[k] == v]
    return stat(q.sort_values("seed").test_wga) if len(q) else None


E = {}
# E1: 2% budget, corr 0.95, quota + random picks, SPARE power fixed to 1
E["e1"] = {k: xrow(tag="e1", grouping=g, arch=a, method="strat_random_equal") for k, (g, a) in {
    "snap1": ("snap@1|p1", "lenet"), "snap5": ("snap@5|p1", "lenet"),
    "traj": ("traj@0-5|p1", "lenet"), "tiny": ("traj@0-5|p1", "tiny")}.items()}
PU = jl("results/ext/purity.jsonl")
PU = PU[(PU["corr"] == 0.95) & (PU.eta == 0) & (PU.arch == "lenet")]
E["rec"] = {k: r1(PU[PU.spec == sp].minority_recall.mean() * 100) for k, sp in
            {"snap1": "snap@1", "snap5": "snap@5", "traj": "traj@0-5"}.items()}
E["params_ratio"] = 48
# E2: full-data SPARE (p = 1), 5% label noise
E["e2"] = {k: xrow(tag="e2p1", eta=e, budget=1.0, method="full_spare", filter=f) for k, (e, f) in {
    "clean": (0.0, "none"), "noisy": (0.05, "none"), "persist": (0.05, "traj_persist"),
    "oracle": (0.05, "oracle")}.items()}
E["e2"]["erm"] = xrow(tag="e2", eta=0.05, budget=1.0, method="full_erm", filter="none")
E["e2"]["lossfilter"] = xrow(tag="e2", eta=0.05, budget=1.0, method="full_spare", filter="gmm_erm")
q = X[(X.tag == "e2p1") & (X.eta == 0.05) & (X.budget == 1.0) & (X["filter"] == "none")]
E["e2"]["noise_mass"] = r1(q.noise_mass.mean() * 100)
q = X[(X.tag == "e2p1") & (X.eta == 0.05) & (X.budget == 1.0) & (X["filter"] == "traj_persist")]
E["e2"]["persist_noise_rm"] = r1(q.noise_removed_frac.mean() * 100)
E["e2"]["persist_min_rm"] = r1(q.minority_removed_frac.mean() * 100)
q = X[(X.tag == "e2") & (X.eta == 0.05) & (X["filter"] == "gmm_erm")]
E["e2"]["loss_min_rm"] = r1(q.minority_removed_frac.mean() * 100)
# E3: ERM-trained LeNet, 90% global magnitude pruning, fine-tuning set (1 epoch of steps)
R = jl("results/ext/prune.jsonl")
R = R[(R.base == "erm") & (R.sparsity == 0.9)]
E["e3"] = {ft: stat(R[(R.score == "magnitude") & (R.ft == ft)].sort_values("seed").test_wga)
           for ft in ["none", "full", "rand5", "strat5", "full_spare"]}
E["e3"]["dense"] = r1(R.drop_duplicates("seed").dense_test_wga.mean())
E["e3"]["snip_rand_none"] = r1(R[(R.score == "snip_random") & (R.ft == "none")].test_wga.mean())
D["ext"] = E


# ---------------------------------------------------------------- write
def b64(p):
    with open(f"{ROOT}/{p}", "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


tpl = open(f"{ROOT}/slides/src/subset_deck.template.html").read()
html = tpl.replace("/*__DATA__*/{}", json.dumps(D, separators=(",", ":")))
for k in ["full", "craig", "epic", "ours"]:
    html = html.replace(f"__PANEL_{k.upper()}__", b64(f"figures/slides/panel_{k}.png"))
os.makedirs(f"{ROOT}/slides", exist_ok=True)
open(f"{ROOT}/slides/subset_selection_deck.html", "w").write(html)
print(json.dumps(D, indent=1)[:4000])
print("wrote slides/subset_selection_deck.html")
