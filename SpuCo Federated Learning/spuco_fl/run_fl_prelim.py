"""Preliminary federated experiments on real SpuCoMNIST (LARGE colour patch, correlation 0.95), 10 clients.

Why 0.95 (not the paper's 0.995): at 0.995 there are ~10 training examples per minority group, and correct FedAvg
makes ~1/10 of a central epoch of progress per round, so worst-group accuracy stays ~0 within our compute budget.
At 0.95 there are ~120 per minority group, and plain ERM is not trivially 0, so the asynchrony effect is visible.

Partition 'concentrated': majority-group examples split evenly over 10 clients, all minority-group examples on clients
0 and 1. Local training: plain SGD lr 0.05, wd 1e-2, batch 32, 1 local epoch per round/update (chosen by a short
sweep, results/sweep*.log). FedAvg: 100 rounds, all clients. Async: horizon 100 time units (fast client = 1 local
epoch per unit; slow clients 5x slower), FedAsync mixing alpha 0.5 with 1/sqrt(1+staleness) decay. SPARE inference
after FedAvg round 2 / async time 3. Central references use the SpuCo protocol (lr 1e-3, momentum 0.9, batch 32).
Reported: test metrics at the checkpoint with the best validation worst-group accuracy (every 5 rounds/units/epochs).

usage: python run_fl_prelim.py WORKER N_WORKERS SEEDS(comma-separated) [ONLY_JOBS(comma-separated) [THREADS]]
"""
import json, os, sys, time
import torch
import fl_spuco as F

worker, n_workers = int(sys.argv[1]), int(sys.argv[2])
seeds = [int(x) for x in sys.argv[3].split(",")]
only = sys.argv[4].split(",") if len(sys.argv) > 4 else None   # optional: run only these job names
torch.set_num_threads(int(sys.argv[5]) if len(sys.argv) > 5 else 1)
OUT = "results/fl"
os.makedirs(OUT, exist_ok=True)
CORR = 0.95
FL = dict(lr=0.05, wd=1e-2, momentum=0.0, bs=32, local_epochs=1, eval_every=5)
MIN, MAJ = (0, 1), (8, 9)  # clients 0,1 hold all minority-group examples; 8,9 only majority ones

JOBS = [  # (name, kind, kwargs)
    ("central_erm", "central", dict(method="erm", epochs=30)),
    ("central_spare", "central", dict(method="spare", epochs=50)),
    ("fedavg_erm", "fedavg", dict(spare=None)),
    ("fedavg_localspare", "fedavg", dict(spare="client")),
    ("fedavg_fedspare", "fedavg", dict(spare="federated")),
    ("async_erm_noneslow", "async", dict(slow=())),
    ("async_erm_majslow", "async", dict(slow=MAJ)),
    ("async_erm_minslow", "async", dict(slow=MIN)),
    ("async_erm_rate_minslow", "async", dict(slow=MIN, rate_correct=True)),
    ("async_fedspare_noneslow", "async", dict(spare="federated", slow=())),
    ("async_fedspare_majslow", "async", dict(spare="federated", slow=MAJ)),
    ("async_fedspare_minslow", "async", dict(spare="federated", slow=MIN)),
    ("async_fedspare_ace_minslow", "async", dict(spare="federated", slow=MIN, agg="ace")),
    ("async_fedspare_rate_minslow", "async", dict(spare="federated", slow=MIN, rate_correct=True)),
]
d = F.load_data("../data", "large", CORR)
todo = [(s, j) for s in seeds for j in JOBS]
for i, (seed, (name, kind, kw)) in enumerate(todo):
    if i % n_workers != worker or (only and name not in only):
        continue
    f = f"{OUT}/{name}_s{seed}.json"
    if os.path.exists(f):
        continue
    parts = F.partition(d["train"], 10, "concentrated", seed=seed)
    t = time.time()
    quiet = lambda m: None
    if kind == "central":
        c = F.central(d, lr=1e-3, wd=1e-2, momentum=0.9, seed=seed, log=quiet, **kw)
        r = dict(selected=c, final=c)
    elif kind == "fedavg":
        r = F.fedavg(d, parts, rounds=100, spare_round=2, seed=seed, log=quiet, **FL, **kw)
    else:
        r = F.async_fl(d, parts, horizon=100, slow_factor=5.0, alpha=0.5, spare_time=3.0, seed=seed, log=quiet,
                       **FL, **kw)
    r.update(name=name, corr=CORR, seed=seed, minutes=(time.time() - t) / 60)
    json.dump(r, open(f, "w"), default=float)
    sel = r["selected"]
    print(f"DONE {name} s{seed}: sel WGA {sel['wga']:.3f} minority {sel['minority']:.3f} "
          f"balanced {sel['balanced']:.3f} avg {sel['avg_trainweighted']:.3f}"
          f" | final WGA {r['final']['wga']:.3f} minority {r['final']['minority']:.3f}"
          + (f" | eff_corr {r['eff_spurious_corr']:.4f} counts {r['counts']}" if 'eff_spurious_corr' in r else "")
          + f" ({r['minutes']:.1f} min)", flush=True)
print("WORKER DONE", flush=True)
