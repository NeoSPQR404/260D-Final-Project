"""Smoke test of the federated pieces of the port on real SpuCoMNIST (short runs, not results)."""
import time, numpy as np, torch
import fl_spuco as F
torch.set_num_threads(1)
d = F.load_data("../data", "large", 0.995)
tr = d["train"]
y, s = tr[1].numpy(), tr[2].numpy()

for mode, kw in [("iid", {}), ("concentrated", {}), ("dirichlet", {"alpha": 0.1})]:
    parts = F.partition(tr, 10, mode, seed=0, **kw)
    m, n = F.minority_counts(tr, parts)
    assert sorted(np.concatenate(parts).tolist()) == list(range(len(y))), mode
    print(f"partition {mode}: sizes {n.tolist()} minority {m.tolist()}")

parts = F.partition(tr, 10, "concentrated", seed=0)
quiet = lambda msg: None
for spare in (None, "client", "federated"):
    t = time.time()
    r = F.fedavg(d, parts, rounds=3, spare=spare, spare_round=1, eval_every=1, seed=0, log=quiet)
    print(f"fedavg concentrated spare={spare}: " + " | ".join(
        f"r{rr} wga {e['wga']:.2f} min {e['minority']:.2f}" for rr, e in r["hist"]) + f"  ({time.time() - t:.0f}s)")

# federated SPARE cluster quality vs true groups, after 1 FedAvg round
model = F.new_model(0)
F.sgd_train(model, tr[0], tr[1], lr=1e-2, wd=1e-2, epochs=1, gen=torch.Generator().manual_seed(0))
probs = [F.predict(model, tr[0][p], probs=True).numpy() for p in parts]
ws, inf = F.fed_spare_weights(probs, [y[p] for p in parts], seed=0)
lab = np.empty(len(y), int)
for p, l in zip(parts, inf["labels"]):
    lab[p] = l
pur = F.cluster_purity(lab, y, s)
print("federated SPARE clusters (size, minority frac):", {k: (v[0], round(v[1], 2)) for k, v in pur.items()})
print("powers", inf["powers"], "silhouette", {c: round(v, 3) for c, v in inf["sil"].items()})
cw = [ws[k].sum() for k in range(10)]
print("client weight mass (federated SPARE):", [round(x, 3) for x in cw])

for agg, slow in [("fedasync", (0, 1)), ("fedasync", (8, 9)), ("ace", (0, 1))]:
    t = time.time()
    r = F.async_fl(d, parts, horizon=4, slow=slow, agg=agg, eval_every=2, seed=0, log=quiet)
    print(f"async {agg} slow={slow}: final wga {r['final']['wga']:.2f} min {r['final']['minority']:.2f} "
          f"counts {r['counts']} eff_corr {r['eff_spurious_corr']:.4f} ({time.time() - t:.0f}s)")

r = F.async_fl(d, parts, horizon=4, slow=(0, 1), agg="fedasync", rate_correct=True, spare="federated",
               eval_every=2, seed=0, log=quiet)
print(f"async fedasync+rate+fedSPARE: final wga {r['final']['wga']:.2f} min {r['final']['minority']:.2f}")

m = F.new_model(0)
t = time.time()
F.sgd_train(m, tr[0][:3200], tr[1][:3200], lr=1e-2, epochs=1, delay=8, gen=torch.Generator().manual_seed(0))
print(f"delayed SGD (Hogwild proxy) ok: {F.evaluate(m, d['test'])['balanced']:.2f} balanced ({time.time() - t:.0f}s)")
print("SMOKE OK")
