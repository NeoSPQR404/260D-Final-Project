"""Job registry for the post-presentation experiments. One job = one (setting, seed) run.

Blocks follow the 'Future plan' slide:
  A  third seed for every row of the presented results (0.95, minority data on clients 0-1, slow factor 5)
  B  sweep: slow factor x correlation, plus the weight-aware rho_eff
  C  baselines: FedBuff, FedStaleWeight, original ACE, size-only cache, FedAU, CVaR (FedSRCVaR-style)
  D  true group labels: GroupDRO and group-balanced weights from true groups (upper bound for inferred groups)
  E  placement: Dirichlet group splits (alpha 0.1, 1) and 50 clients with 20% participation
  F  Hogwild limit (one SGD step per update) and differentially private cluster statistics
Tiers set the run order: 1 first. Tier 4 (a third seed for blocks B-F) runs only if time allows.
"""
FL = dict(lr=0.05, wd=1e-2, momentum=0.0, bs=32, local_epochs=1)
ASYNC = dict(horizon=100, slow_factor=5.0, alpha=0.5, spare_time=3.0, eval_every=5.0)
FEDAVG = dict(rounds=100, spare_round=2, eval_every=5)

BLOCKS = [
    dict(id="A", title="Third seed for the presented results"),
    dict(id="B", title="Sweep: slow factor x correlation"),
    dict(id="C", title="Async and participation baselines"),
    dict(id="D", title="True group labels (upper bound)"),
    dict(id="E", title="Realistic placement"),
    dict(id="F", title="Hogwild limit and private cluster counts"),
]
ORDER = {b["id"]: i for i, b in enumerate(BLOCKS)}
CONC = ("concentrated", 10, 2)


def tier(block, seed):
    if block == "A":
        return 1
    if block in "CD":
        return {0: 1, 1: 2}.get(seed, 4)
    return {0: 2, 1: 3}.get(seed, 4)


def _cells():
    """(block, cell, title, kind, corr, partition, slow, kwargs)"""
    out = []
    add = lambda *a: out.append(a)
    # A: the presented table, new seed 2
    add("A", "central_erm", "Central ERM", "central", 0.95, None, None, dict(method="erm", epochs=30))
    add("A", "central_spare", "Central SPARE", "central", 0.95, None, None, dict(method="spare", epochs=50))
    add("A", "fedavg_erm", "FedAvg ERM", "fedavg", 0.95, CONC, None, dict(spare=None))
    add("A", "fedavg_localspare", "FedAvg + client-local SPARE", "fedavg", 0.95, CONC, None, dict(spare="client"))
    add("A", "fedavg_fedspare", "FedAvg + federated SPARE", "fedavg", 0.95, CONC, None, dict(spare="federated"))
    for sl, nm in (("none", "no slow"), ("maj", "majority slow"), ("min", "minority slow")):
        add("A", f"async_erm_{sl}slow", f"Async ERM, {nm}", "async", 0.95, CONC, sl, dict())
    add("A", "async_erm_rate_minslow", "Async ERM + 1/rate, minority slow", "async", 0.95, CONC, "min",
        dict(rate_correct=True))
    for sl, nm in (("none", "no slow"), ("maj", "majority slow"), ("min", "minority slow")):
        add("A", f"async_fedspare_{sl}slow", f"Async fed. SPARE, {nm}", "async", 0.95, CONC, sl,
            dict(spare="federated"))
    add("A", "async_fedspare_ace_minslow", "Ours: fed. SPARE + group cache, minority slow", "async", 0.95, CONC,
        "min", dict(spare="federated", agg="cache"))
    add("A", "async_fedspare_rate_minslow", "Ours: fed. SPARE + 1/rate, minority slow", "async", 0.95, CONC, "min",
        dict(spare="federated", rate_correct=True))
    # B: sweep
    meth = {"fs": ("fed. SPARE", dict(spare="federated")),
            "rate": ("fed. SPARE + 1/rate", dict(spare="federated", rate_correct=True)),
            "cache": ("fed. SPARE + group cache", dict(spare="federated", agg="cache"))}
    for corr in (0.9, 0.95, 0.965, 0.995):
        for f in ((1, 2, 5, 10) if corr != 0.995 else (1, 5)):
            for m, (mt, kw) in meth.items():
                if f == 1 and m == "rate":
                    continue   # identical to plain FedAsync when no client is slow
                add("B", f"c{corr}_f{f}_{m}", f"{mt}, corr {corr}, slow x{f}", "async", corr, CONC,
                    "none" if f == 1 else "min", dict(kw, slow_factor=float(f)))
    # C: baselines, 0.95, minority slow x5
    for agg, nm in (("fedbuff", "FedBuff"), ("fsw", "FedStaleWeight (buffered)"), ("cache_uniform", "ACE (original)")):
        ex = dict(server_lr=0.4) if agg in ("fsw", "fedbuff") else {}   # buffered rules diverged at server lr 1 with SPARE weights
        add("C", f"{agg}_erm", f"{nm}, ERM", "async", 0.95, CONC, "min", dict(agg=agg, **ex))
        add("C", f"{agg}_fs", f"{nm} + fed. SPARE", "async", 0.95, CONC, "min", dict(agg=agg, spare="federated", **ex))
    add("C", "fedbuff_fs_noneslow", "FedBuff + fed. SPARE, no slow client (control)", "async", 0.95, CONC, "none",
        dict(agg="fedbuff", spare="federated", server_lr=0.4))
    add("C", "cache_size_fs", "Size-only cache + fed. SPARE", "async", 0.95, CONC, "min",
        dict(agg="cache_size", spare="federated"))
    pp = [0.2, 0.2] + [1.0] * 8
    add("C", "pp_mean_erm", "FedAvg, minority clients join 20% of rounds", "fedavg", 0.95, CONC, None,
        dict(part_prob=pp, agg="mean"))
    add("C", "pp_fedau_erm", "FedAU, minority clients join 20% of rounds", "fedavg", 0.95, CONC, None,
        dict(part_prob=pp, agg="fedau"))
    add("C", "pp_mean_fs", "FedAvg + fed. SPARE, 20% participation", "fedavg", 0.95, CONC, None,
        dict(part_prob=pp, agg="mean", spare="federated"))
    add("C", "pp_fedau_fs", "FedAU + fed. SPARE, 20% participation", "fedavg", 0.95, CONC, None,
        dict(part_prob=pp, agg="fedau", spare="federated"))
    add("C", "cvar_async", "CVaR loss (FedSRCVaR-style), async, minority slow", "async", 0.95, CONC, "min",
        dict(loss="cvar"))
    add("C", "cvar_async_rate", "CVaR loss + 1/rate, async, minority slow", "async", 0.95, CONC, "min",
        dict(loss="cvar", rate_correct=True))
    add("C", "cvar_fedavg", "CVaR loss, FedAvg", "fedavg", 0.95, CONC, None, dict(loss="cvar"))
    # D: true group labels
    add("D", "central_groupdro", "Central GroupDRO (true groups)", "central", 0.95, None, None,
        dict(method="groupdro", epochs=50))
    add("D", "central_oracle", "Central, true-group balanced", "central", 0.95, None, None,
        dict(method="oracle", epochs=50))
    add("D", "central_spare_c0.995", "Central SPARE, corr 0.995 (inferred groups)", "central", 0.995, None, None,
        dict(method="spare", epochs=50))
    add("D", "central_oracle_c0.995", "Central, true-group balanced, corr 0.995", "central", 0.995, None, None,
        dict(method="oracle", epochs=50))
    add("D", "fedavg_oracle", "FedAvg, true-group balanced", "fedavg", 0.95, CONC, None, dict(spare="oracle"))
    add("D", "async_oracle_minslow", "Async true groups, minority slow", "async", 0.95, CONC, "min",
        dict(spare="oracle"))
    add("D", "async_oracle_rate_minslow", "Async true groups + 1/rate, minority slow", "async", 0.95, CONC, "min",
        dict(spare="oracle", rate_correct=True))
    add("D", "async_oracle_cache_minslow", "Async true groups + group cache, minority slow", "async", 0.95, CONC,
        "min", dict(spare="oracle", agg="cache"))
    # E: placement
    for a in (0.1, 1.0):
        P = ("dirichlet", 10, a)
        add("E", f"dir{a}_fedavg_localspare", f"Dirichlet {a}: FedAvg + local SPARE", "fedavg", 0.95, P, None,
            dict(spare="client"))
        add("E", f"dir{a}_fedavg_fedspare", f"Dirichlet {a}: FedAvg + fed. SPARE", "fedavg", 0.95, P, None,
            dict(spare="federated"))
        add("E", f"dir{a}_async_noneslow", f"Dirichlet {a}: async fed. SPARE, no slow", "async", 0.95, P, "none",
            dict(spare="federated"))
        add("E", f"dir{a}_async_minslow", f"Dirichlet {a}: async fed. SPARE, top-2 minority clients slow", "async",
            0.95, P, "min", dict(spare="federated"))
        add("E", f"dir{a}_async_rate_minslow", f"Dirichlet {a}: + 1/rate", "async", 0.95, P, "min",
            dict(spare="federated", rate_correct=True))
        add("E", f"dir{a}_async_cache_minslow", f"Dirichlet {a}: + group cache", "async", 0.95, P, "min",
            dict(spare="federated", agg="cache"))
    P50 = ("concentrated", 50, 5)
    for sp, nm in ((None, "ERM"), ("client", "local SPARE"), ("federated", "fed. SPARE")):
        add("E", f"k50_{sp or 'erm'}", f"50 clients, 20% per round: FedAvg {nm}", "fedavg", 0.95, P50, None,
            dict(spare=sp, frac=0.2, rounds=300, eval_every=10))
    # F: Hogwild limit, DP
    for sl, nm, kw in (("none", "no slow", {}), ("min", "minority slow", {}), ("min", "minority slow + 1/rate",
                                                                            dict(rate_correct=True))):
        add("F", f"hogwild_{sl}slow" + ("_rate" if kw else ""), f"Hogwild limit (1 step/update), {nm}", "async",
            0.95, CONC, sl, dict(spare="federated", agg="delta", local_steps=1, server_lr=0.1, delta_cap=1.0, **kw))
    for sig in (10, 50, 200):
        add("F", f"dp{sig}_fedavg_fs", f"FedAvg + fed. SPARE, DP noise sigma {sig}", "fedavg", 0.95, CONC, None,
            dict(spare="federated", spare_kw=dict(dp_sigma=float(sig))))
    return out


def jobs():
    js = []
    for b, cell, title, kind, corr, part, slow, kw in _cells():
        seeds = (2,) if b == "A" else (0, 1, 2)
        for sd in seeds:
            js.append(dict(id=f"{b}/{cell}/s{sd}", block=b, cell=cell, title=title, kind=kind, corr=corr, part=part,
                           slow=slow, kw=kw, seed=sd, tier=tier(b, sd)))
    order = {c[1]: i for i, c in enumerate(_cells())}
    js.sort(key=lambda j: (j["tier"], ORDER[j["block"]], order[j["cell"]], j["seed"]))
    return js


if __name__ == "__main__":
    import collections
    js = jobs()
    print(len(js), "jobs;", dict(collections.Counter(j["tier"] for j in js)),
          dict(collections.Counter(j["block"] for j in js)))
