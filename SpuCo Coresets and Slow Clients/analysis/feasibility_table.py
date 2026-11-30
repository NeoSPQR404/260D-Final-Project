"""Build the feasibility (go/no-go) numbers from results JSONL files. No numbers are typed by hand."""
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORR = 0.99


def jl(path):
    if not os.path.exists(path):
        return pd.DataFrame()
    with open(path) as fh:
        return pd.DataFrame([json.loads(l) for l in fh if l.strip()])


def ms(x):
    x = np.asarray(list(x), float)
    if len(x) == 0:
        return "–"
    return f"{x.mean():.1f}" + (f" ± {x.std(ddof=1):.1f}" if len(x) > 1 else "") + f" (n={len(x)})"


def main():
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_colwidth", 40)
    refs = jl(f"{ROOT}/results/central_refs.jsonl")
    refs = refs[(refs["corr"] == CORR) & (refs.warmup == 1)] if len(refs) else refs
    print(f"== Central full-data references (corr {CORR}, warm-up 1)")
    for m, x in refs.groupby("method"):
        print(f"  {m:10s} WGA {ms(x.test_wga)}  avg {ms(x.test_avg_acc)}  min {ms(x.test_min_acc)}  "
              f"best ep {list(x.best_epoch)}")

    A = jl(f"{ROOT}/results/taskA/train.jsonl")
    if len(A):
        A = A[(A["corr"] == CORR) & (A.protocol == "equal_step")]
        print(f"\n== Task A (equal-step, corr {CORR})")
        rows = []
        for (m, b), x in A.groupby(["method", "budget"], sort=False):
            rows.append({"method": m, "budget": b, "WGA": ms(x.test_wga), "avg": ms(x.test_avg_acc),
                         "min acc": ms(x.test_min_acc), "#minority sel": list(x.n_minority_sel),
                         "minority mass": [round(v, 3) for v in x.minority_mass_weights],
                         "best ep": list(x.best_epoch)})
        print(pd.DataFrame(rows).sort_values(["budget", "method"]).to_string(index=False))

    B = jl(f"{ROOT}/results/taskB/feasibility.jsonl")
    if len(B):
        print(f"\n== Task B (async FL, corr {CORR}, minority on slow clients unless noted)")
        rows = []
        for n, x in B.groupby("name", sort=False):
            r = {"row": n, "WGA": ms(x.test_wga), "min acc": ms(x.test_min_acc), "avg": ms(x.test_avg_acc),
                 "rho_raw": f"{x.rho_eff_raw.mean():.4f}", "rho_w": f"{x.rho_eff_weighted.mean():.4f}",
                 "u_slow": [u[:2] for u in x.updates_per_client], "u_fast(mean)": f"{np.mean([np.mean(u[2:]) for u in x.updates_per_client]):.1f}",
                 "t_best": ms(x.time_to_best), "samples(M)": f"{x.samples_trained.mean() / 1e6:.2f}",
                 "sel_units(M)": f"{x.selection_units.mean() / 1e6:.3f}"}
            if "grad_cos_sample" in x and x.grad_cos_sample.notna().any():
                r["cos(sample g, full g)"] = f"{x.grad_cos_sample.mean():.3f}"
                r["cos(update, full g)"] = f"{x.grad_cos_update.mean():.3f}"
            rows.append(r)
        print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
