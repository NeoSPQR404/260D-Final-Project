"""New code == old code on short runs (same seed, same seeded model)."""
import time, torch, numpy as np
torch.set_num_threads(1)
import fl_ext as E, fl_spuco as B
d = E.load(0.95)
parts = B.partition(d["train"], 10, "concentrated", seed=0)
FL = dict(lr=0.05, wd=1e-2, momentum=0.0, bs=32, local_epochs=1, eval_every=1)
def same(a, b):
    return all(abs(x[1]["wga"] - y[1]["wga"]) < 1e-9 and abs(x[1]["balanced"] - y[1]["balanced"]) < 1e-9
               for x, y in zip(a["hist"], b["hist"])) and len(a["hist"]) == len(b["hist"])
t = time.time()
for kw in [dict(spare="federated", slow=(0, 1), rate_correct=True), dict(spare="federated", slow=(0, 1), agg="ace")]:
    old = B.async_fl(d, parts, 5, slow_factor=5.0, alpha=0.5, spare_time=3.0, seed=3, log=lambda m: None, **FL, **kw)
    kw2 = dict(kw); kw2["agg"] = "cache" if kw.get("agg") == "ace" else "fedasync"
    new = E.async2(d, parts, 5, slow_factor=5.0, alpha=0.5, spare_time=3.0, seed=3, **FL, **kw2)
    print("async", kw, same(old, new), old["counts"], new["counts"], round(new["rho_eff_w"], 4), f"{time.time()-t:.0f}s", flush=True)
old = B.fedavg(d, parts, 3, spare="federated", spare_round=1, seed=3, log=lambda m: None, **FL)
new = E.fedavg2(d, parts, 3, spare="federated", spare_round=1, seed=3, **FL)
print("fedavg", same(old, new), f"{time.time()-t:.0f}s", flush=True)
