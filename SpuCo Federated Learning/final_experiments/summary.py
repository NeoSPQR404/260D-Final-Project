"""Markdown tables of finished results (WGA %, mean ± sample sd over seeds)."""
import json, glob, os, sys
import numpy as np
from jobs import jobs
R = {}
for f in glob.glob("results/*.json"):
    r = json.load(open(f)); R[r["id"]] = r
J = jobs()
cells, order = {}, []
for j in J:
    k = (j["block"], j["cell"])
    if k not in cells:
        cells[k] = dict(title=j["title"], runs=[]); order.append(k)
    if j["id"] in R:
        cells[k]["runs"].append(R[j["id"]])
fmt = lambda v: "–" if not v else (f"{np.mean(v):.1f}" + (f" ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else ""))
for b in sys.argv[1:] or "ABCDEF":
    rows = [(k, cells[k]) for k in order if k[0] == b and cells[k]["runs"]]
    if not rows:
        continue
    print(f"\n### Block {b}\n\n| Setting | Seeds | WGA % | Final WGA % | ρ_eff | ρ_eff^w |\n|---|---|---|---|---|---|")
    for (bb, c), d in rows:
        rs = d["runs"]; w = [r["selected"]["wga"] * 100 for r in rs]; fw = [r["final"]["wga"] * 100 for r in rs]
        rho = f"{np.mean([r['eff_spurious_corr'] for r in rs]):.3f}" if "rho_eff_w" in rs[0] else "–"
        rw = f"{np.mean([r['rho_eff_w'] for r in rs]):.3f}" if "rho_eff_w" in rs[0] else "–"
        seeds = ", ".join(f"{x:.1f}" for x in w)
        print(f"| {d['title']} | {seeds} | {fmt(w)} | {fmt(fw)} | {rho} | {rw} |")
