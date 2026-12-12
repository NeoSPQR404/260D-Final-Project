"""Checks that the notebook's functions give exactly the same results as the code that produced our reported numbers
(spuco_fl/fl_spuco.py), on short runs with the experiment settings. Run from this folder (needs ../data, built by
../spuco_data.py)."""
import sys, json, nbformat, torch
torch.set_num_threads(1)
sys.path.insert(0, "..")          # spuco_data.py, imported by the notebook
sys.path.insert(0, "../spuco_fl")
import fl_spuco as OLD

nb = nbformat.read("../spuco_fl_experiments.ipynb", 4)
ns = {}
KEEP = ("def ", "@", "import ", "from ", "class ", "K =", "MIN, MAJ", "JOBS =", "FL =", "fmt =", "torch.set_num_threads",
        "if not hasattr")
for c in nb.cells:
    if c.cell_type != "code":
        continue
    src = c.source
    if src.startswith("ROOT ="):                      # configuration cell, with 1 thread
        exec(src.replace("THREADS = 2", "THREADS = 1"), ns)
        continue
    blocks = []
    for blk in src.split("\n\n"):                    # keep only definitions; drop experiment / demo code
        first = next((l for l in blk.splitlines() if l.strip() and not l.lstrip().startswith("#")), "")
        if first.startswith(KEEP):
            blocks.append(blk)
    exec("\n\n".join(blocks), ns)

OLD.new_model = ns["new_model"]     # same (now seeded) initialization in both, so the rest of the code can be compared
data = OLD.load_data("../data", "large", 0.95)
parts = OLD.partition(data["train"], 10, "concentrated", seed=1)
assert all((a == b).all() for a, b in zip(parts, ns["partition"](data["train"], 10, "concentrated", seed=1)))
quiet = lambda m: None
FL = dict(lr=0.05, wd=1e-2, momentum=0.0, bs=32, local_epochs=1)
same = lambda h1, h2: all(t1 == t2 and all(abs(e1[k] - e2[k]) == 0 for k in e1) for (t1, e1), (t2, e2) in zip(h1, h2)) and len(h1) == len(h2)

r_old = OLD.fedavg(data, parts, rounds=3, spare="federated", spare_round=2, eval_every=1, seed=1, log=quiet, **FL)
r_new = ns["fedavg"](data, parts, rounds=3, spare="federated", spare_round=2, eval_every=1, seed=1, log=quiet, **FL)
print("FedAvg + federated SPARE identical:", same(r_old["hist"], r_new["hist"]))

for kw in (dict(spare="federated", slow=(0, 1), rate_correct=True), dict(spare="federated", slow=(0, 1), agg="ace")):
    a = OLD.async_fl(data, parts, horizon=6, slow_factor=5.0, alpha=0.5, spare_time=3.0, eval_every=2, seed=1, log=quiet, **FL, **kw)
    b = ns["async_fl"](data, parts, horizon=6, slow_factor=5.0, alpha=0.5, spare_time=3.0, eval_every=2, seed=1, log=quiet, **FL, **kw)
    print(f"async {kw} identical:", same(a["hist"], b["hist"]) and a["counts"] == b["counts"] and a["eff_spurious_corr"] == b["eff_spurious_corr"])

c_old = OLD.central(data, "spare", epochs=2, seed=1, log=quiet)
c_new = ns["central"](data, "spare", epochs=2, seed=1, log=quiet)
print("central SPARE identical:", all(c_old[k] == c_new[k] for k in ("wga", "balanced", "minority", "avg_trainweighted")))

# the selection rule the notebook uses = the one our summary table used (summarize_fl.py)
import glob
mism = 0
for f in glob.glob("../spuco_fl/results/fl/*.json"):
    r = json.load(open(f))
    if "hist" not in r:
        continue
    h = [(t, e) for t, e in r["hist"]]
    i = max(range(len(h)), key=lambda j: (h[j][1]["val_wga"], j))
    mism += ns["_summary"](h)["selected"]["wga"] != h[i][1]["wga"]
print("notebook selection rule matches the summary's on all saved runs:", mism == 0)

a = ns["fedavg"](data, parts, rounds=2, spare="federated", spare_round=1, eval_every=1, seed=3, log=quiet, **FL)
b = ns["fedavg"](data, parts, rounds=2, spare="federated", spare_round=1, eval_every=1, seed=3, log=quiet, **FL)
print("notebook run twice with the same seed identical:", same(a["hist"], b["hist"]))
