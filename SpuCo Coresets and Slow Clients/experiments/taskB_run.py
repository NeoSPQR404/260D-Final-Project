"""Run one async-FL configuration (simulator v2, teammate protocol defaults); appends a row to
results/taskB/<out>.jsonl. Feasibility-round rows (results/taskB/feasibility.jsonl) came from fl/simulator_v1.py."""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from experiments.common import load_D, append_jsonl, done_keys, ROOT  # noqa: E402
from fl.simulator import Sim  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--name", required=True, help="row label")
p.add_argument("--corr", type=float, default=0.95)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--n_clients", type=int, default=10)
p.add_argument("--n_slow", type=int, default=2)
p.add_argument("--slow_factor", type=float, default=5.0)
p.add_argument("--placement", choices=["slow", "fast"], default="slow",
               help="slow: the minority-holding clients 0-1 are slow; fast: clients 8-9 (majority only) are slow")
p.add_argument("--server", choices=["plain", "rate", "cache"], default="plain")
p.add_argument("--alpha", type=float, default=0.5)
p.add_argument("--staleness_exp", type=float, default=0.5)
p.add_argument("--mix_cap", type=float, default=0.9)
p.add_argument("--mass_weighting", type=int, default=1, help="lambda_k = SPARE mass / mean after SPARE")
p.add_argument("--class_norm", type=int, default=1, help="SPARE weights normalised to total 1 per class")
p.add_argument("--use_spare", type=int, default=1)
p.add_argument("--group_inference", choices=["federated", "local"], default="federated")
p.add_argument("--spare_time", type=float, default=3.0)
p.add_argument("--spare_features", choices=["snapshot", "trajectory"], default="snapshot",
               help="federated SPARE features: softmax at spare_time, or concatenated over traj_points snapshots")
p.add_argument("--traj_points", type=int, default=4)
p.add_argument("--spare_k", type=int, default=-1)
p.add_argument("--max_k", type=int, default=5)
p.add_argument("--slow_policy", default="full",
               choices=["full", "random", "craig", "epic", "gcfl", "strat_random", "oracle_gcfl", "fewer_steps"])
p.add_argument("--coreset_frac", type=float, default=0.2)
p.add_argument("--coreset_loss_scale", type=int, default=0, help="scale loss by n_k/m (CRAIG-style step scaling)")
p.add_argument("--reselect_every", type=int, default=5, help="slow-client rounds between reselections; 0=static")
p.add_argument("--clock", choices=["epochs", "samples"], default="epochs")
p.add_argument("--comm", type=float, default=0.0, help="comm time per round in time units (0 = compute-only)")
p.add_argument("--jitter", type=float, default=0.05)
p.add_argument("--lr", type=float, default=0.05)
p.add_argument("--momentum", type=float, default=0.0)
p.add_argument("--wd", type=float, default=1e-2)
p.add_argument("--bs", type=int, default=32)
p.add_argument("--horizon", type=float, default=100.0)
p.add_argument("--eval_every", type=float, default=5.0)
p.add_argument("--tie", choices=["latest", "earliest"], default="latest")
p.add_argument("--log_grad", type=int, default=0)
p.add_argument("--out", default="aligned")
a = p.parse_args()

out = f"{ROOT}/results/taskB/{a.out}.jsonl"
if (a.name, a.corr, a.seed) in done_keys(out, ["name", "corr", "seed"]):
    print("done already", a.name, a.seed)
    sys.exit(0)
D = load_D(a.corr)
print("device:", D["train"]["Xf"].device, flush=True)
t0 = time.time()
r = Sim(D, a).run()
row = {"name": a.name, "simulator": "v2", **vars(a), **r, "wall_s": time.time() - t0}
append_jsonl(out, row)
print(f"{a.name} seed={a.seed}: WGA {r['test_wga']:.1f} min {r['test_min_acc']:.1f} avg {r['test_avg_acc']:.1f} "
      f"rho_raw {r['rho_eff_raw']:.4f} rho_w {r['rho_eff_weighted']:.4f} u={r['updates_per_client']} "
      f"t_best {r['time_to_best']:.0f} sel {r['selection_time_units']:.1f} wall {time.time() - t0:.0f}s", flush=True)
