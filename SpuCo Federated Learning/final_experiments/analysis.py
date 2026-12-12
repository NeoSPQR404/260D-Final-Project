"""Does rho_eff or rho_eff^w predict worst-group accuracy? Spearman rank correlation over async runs."""
import json, glob
import numpy as np
from scipy.stats import spearmanr
rows = []
for f in glob.glob("results/*.json"):
    r = json.load(open(f))
    if "rho_eff_w" not in r or r["block"] == "E":
        continue
    rows.append((r["id"], r["corr"], r["selected"]["wga"] * 100, r["eff_spurious_corr"], r["rho_eff_w"], r["block"]))
w = np.array([x[2] for x in rows]); rho = np.array([x[3] for x in rows]); rw = np.array([x[4] for x in rows])
print(f"{len(rows)} async runs (concentrated placement, blocks A-D, F)")
print("Spearman WGA vs rho_eff   :", spearmanr(w, rho))
print("Spearman WGA vs rho_eff^w :", spearmanr(w, rw))
fs = [i for i, x in enumerate(rows) if ("_fs" in x[0] or "fedspare" in x[0] or "oracle" in x[0] or "cache" in x[0] or "rate" in x[0]) and "erm" not in x[0]]
print(f"group-robust runs only ({len(fs)}):", "rho", spearmanr(w[fs], rho[fs])[0].round(3), "rho_w", spearmanr(w[fs], rw[fs])[0].round(3))
for c in sorted(set(x[1] for x in rows)):
    idx = [i for i, x in enumerate(rows) if x[1] == c and i in fs]
    if len(idx) > 3:
        print(f"  corr {c}: n={len(idx)} rho {spearmanr(w[idx], rho[idx])[0]:.3f}  rho_w {spearmanr(w[idx], rw[idx])[0]:.3f}")
