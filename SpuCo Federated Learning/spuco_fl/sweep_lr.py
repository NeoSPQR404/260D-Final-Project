"""Learning-rate check for correct FedAvg (after the aliasing fix): concentrated partition, 0.995, seed 0, 30 rounds.
usage: python sweep_lr.py WORKER N_WORKERS"""
import json, sys, time, torch
import fl_spuco as F
torch.set_num_threads(1)
w, n = int(sys.argv[1]), int(sys.argv[2])
d = F.load_data("../data", "large", 0.995)
parts = F.partition(d["train"], 10, "concentrated", seed=0)
cfgs = [(sp, lr, mom) for (lr, mom) in [(1e-2, 0.9), (5e-2, 0.0), (3e-3, 0.9)] for sp in (None, "federated")]
for i, (sp, lr, mom) in enumerate(cfgs):
    if i % n != w:
        continue
    t = time.time()
    r = F.fedavg(d, parts, rounds=30, lr=lr, momentum=mom, wd=1e-2, spare=sp, spare_round=1, eval_every=5, seed=0,
                 log=lambda m: None)
    traj = [(rr, round(e["val_wga"], 2), round(e["balanced"], 2), round(e["majority"], 2)) for rr, e in r["hist"]]
    s = r["selected"]
    print(f"SWEEP spare={sp} lr={lr} mom={mom}: sel WGA {s['wga']:.3f} minority {s['minority']:.3f} "
          f"avg {s['avg_trainweighted']:.3f} at r{s['at']} | traj (r, valWGA, bal, maj) {traj} ({(time.time()-t)/60:.1f} min)",
          flush=True)
