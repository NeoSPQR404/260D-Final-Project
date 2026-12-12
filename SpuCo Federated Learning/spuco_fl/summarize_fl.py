"""Aggregate results/fl/*.json: mean +- std over seeds. Checkpoint = best validation worst-group accuracy, ties broken
by the LATEST checkpoint (so a run whose val WGA is 0 throughout is reported at its end, not at its first eval)."""
import glob, json, collections
import numpy as np

rows = collections.defaultdict(list)
for f in sorted(glob.glob("results/fl/*.json")):
    r = json.load(open(f))
    if "hist" in r:
        h = r["hist"]
        i = max(range(len(h)), key=lambda j: (h[j][1]["val_wga"], j))
        e = h[i][1]
    else:
        e = r["selected"]
    rows[r["name"]].append(dict(wga=e["wga"], minority=e["minority"], avg=e["avg_trainweighted"],
                                eff=r.get("eff_spurious_corr"), counts=r.get("counts")))
order = ["central_erm", "central_spare", "fedavg_erm", "fedavg_localspare", "fedavg_fedspare",
         "async_erm_noneslow", "async_erm_majslow", "async_erm_minslow", "async_erm_rate_minslow",
         "async_fedspare_noneslow", "async_fedspare_majslow", "async_fedspare_minslow",
         "async_fedspare_ace_minslow", "async_fedspare_rate_minslow"]
fmt = lambda v: f"{100*np.mean(v):.1f} ± {100*np.std(v, ddof=1):.1f}" if len(v) > 1 else f"{100*v[0]:.1f}"
out = {}
for n in order:
    if n not in rows:
        continue
    R = rows[n]
    w, m, a = [x["wga"] for x in R], [x["minority"] for x in R], [x["avg"] for x in R]
    eff = [x["eff"] for x in R if x["eff"] is not None]
    line = f"{n:30s} n={len(R)}  WGA {fmt(w):14s} minority {fmt(m):14s} avg {fmt(a):12s}"
    if eff:
        line += f" eff_corr {np.mean(eff):.4f}"
    print(line)
    out[n] = dict(n=len(R), wga=w, minority=m, avg=a, eff=eff)
json.dump(out, open("results/fl_summary.json", "w"), indent=1)
