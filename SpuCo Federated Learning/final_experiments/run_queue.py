"""Worker: takes the next unclaimed job in tier order, runs it, writes results/<id>.json.

usage: python run_queue.py WORKER [--max-minutes M] [--smoke] [--tiers 1,2,3]
Several workers share the queue through lock files in claims/. Delete claims/ before (re)starting all workers.
A worker stops starting new jobs after M minutes, or when the file STOP exists.
--smoke: tiny horizons, results in smoke/ (checks every code path quickly).
"""
import argparse, json, os, sys, time, traceback
import numpy as np
import torch

ap = argparse.ArgumentParser()
ap.add_argument("worker", type=int)
ap.add_argument("--max-minutes", type=float, default=1e9)
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--tiers", default="1,2,3,4")
ap.add_argument("--only", default="")
a = ap.parse_args()
torch.set_num_threads(1)
import fl_ext as E
import fl_spuco as B
from jobs import jobs, FL, ASYNC, FEDAVG

ROOT = "smoke" if a.smoke else "."
RES, CLAIM, PROG, LOG = (os.path.join(ROOT, d) for d in ("results", "claims", "progress", "logs"))
for d in (RES, CLAIM, PROG, LOG):
    os.makedirs(d, exist_ok=True)
safe = lambda jid: jid.replace("/", "__")
tiers = {int(x) for x in a.tiers.split(",")}
log = open(os.path.join(LOG, f"worker{a.worker}.log"), "a")
start, data, data_corr = time.time(), None, None


def say(m):
    log.write(time.strftime("%Y-%m-%d %H:%M:%S ") + m + "\n"); log.flush()


def run(j):
    global data, data_corr
    if data_corr != j["corr"]:
        data = None
        data = E.load(j["corr"]); data_corr = j["corr"]
    tr = data["train"]
    seed = j["seed"]
    f_prog = os.path.join(PROG, safe(j["id"]) + ".json")
    t0 = time.time()

    def progress(frac):
        json.dump(dict(id=j["id"], frac=frac, started=t0, worker=a.worker, at=time.time()), open(f_prog, "w"))

    progress(0.0)
    kw = dict(j["kw"])
    parts, slow = None, ()
    if j["part"]:
        mode, n, x = j["part"]
        parts = (B.partition(tr, n, mode, seed=seed, n_minority_clients=x) if mode == "concentrated"
                 else B.partition(tr, n, mode, seed=seed, alpha=x))
        m_k, n_k = B.minority_counts(tr, parts)
        slow = {"none": (), "maj": (8, 9), None: (),
                "min": (0, 1) if mode == "concentrated" else tuple(int(i) for i in np.argsort(-m_k)[:2])}[j["slow"]]
    if j["kind"] == "central":
        if a.smoke:
            kw["epochs"] = 1
        r = E.central2(data, seed=seed, progress=progress, **kw)
    elif j["kind"] == "fedavg":
        p = dict(FEDAVG, **FL); p.update(kw)
        if a.smoke:
            p.update(rounds=3, spare_round=1, eval_every=1)
        r = E.fedavg2(data, parts, seed=seed, progress=progress, **p)
    else:
        p = dict(ASYNC, **FL); p.update(kw); p["slow"] = slow
        if a.smoke:
            p.update(horizon=4.0, spare_time=1.0, eval_every=1.0)
        r = E.async2(data, parts, seed=seed, progress=progress, **p)
    r.update(id=j["id"], block=j["block"], cell=j["cell"], title=j["title"], corr=j["corr"], seed=seed,
             slow_clients=list(slow), minutes=(time.time() - t0) / 60, finished=time.time())
    if parts is not None:
        m_k, n_k = B.minority_counts(tr, parts)
        r.update(m_k=m_k.tolist(), n_k=n_k.tolist())
    json.dump(r, open(os.path.join(RES, safe(j["id"]) + ".json"), "w"), default=float)
    os.remove(f_prog)
    sel = r["selected"]
    say(f"DONE {j['id']}: WGA {sel['wga']:.3f} minority {sel['minority']:.3f} final WGA {r['final']['wga']:.3f}"
        + (f" rho {r['eff_spurious_corr']:.4f} rho_w {r['rho_eff_w']:.4f}" if "rho_eff_w" in r else "")
        + f" ({r['minutes']:.1f} min)")


say(f"worker {a.worker} start")
for j in jobs():
    if j["tier"] not in tiers or (a.only and not any(j["id"].startswith(o) for o in a.only.split(","))):
        continue
    if os.path.exists("STOP") or (time.time() - start) / 60 > a.max_minutes:
        break
    if any(os.path.exists(os.path.join(RES, safe(j["id"]) + ext)) for ext in (".json", ".err")):
        continue   # done, or failed (delete the .err file to retry)
    try:
        fd = os.open(os.path.join(CLAIM, safe(j["id"])), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(fd)
    except FileExistsError:
        continue
    say(f"START {j['id']}")
    try:
        run(j)
    except Exception:
        err = traceback.format_exc()
        open(os.path.join(RES, safe(j["id"]) + ".err"), "w").write(err)
        say(f"FAIL {j['id']}: {err.splitlines()[-1]}")
        try:
            os.remove(os.path.join(PROG, safe(j["id"]) + ".json"))
        except OSError:
            pass
say(f"worker {a.worker} exit")
