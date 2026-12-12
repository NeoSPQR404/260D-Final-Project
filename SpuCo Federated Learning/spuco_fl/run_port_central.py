"""Port: centralized ERM and SPARE on SpuCoMNIST (LARGE, 0.995), 3 seeds, SpuCo protocol
(LeNet, SGD momentum 0.9, batch 32, wd 1e-2, early stopping on val worst-group accuracy).
ERM lr 1e-3 (paper). SPARE lr 1e-3 (authors' notebook; the paper's 1e-2 collapses), inference 1 epoch at lr 1e-3."""
import json, sys, time, torch
import fl_spuco as F
torch.set_num_threads(1)
d = F.load_data("../data", "large", 0.995)
out = {}
for method, epochs in [("spare", 50), ("erm", 30)]:
    for seed in (0, 1, 2):
        t = time.time()
        r = F.central(d, method, epochs=epochs, lr=1e-3, wd=1e-2, seed=seed, log=lambda m: print(m, flush=True))
        r["minutes"] = (time.time() - t) / 60
        out[f"{method}_s{seed}"] = r
        json.dump(out, open("results/port_central.json", "w"), indent=1, default=str)
        print("RESULT", method, seed, {k: round(v, 4) for k, v in r.items() if isinstance(v, float)}, flush=True)
print("ALLDONE")
