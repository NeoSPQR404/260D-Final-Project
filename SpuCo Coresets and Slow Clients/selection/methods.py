"""Data-selection methods with a common interface.

Every method: select(ctx, frac, seed) -> dict(idx=np.int64 array of train indices,
weights=np.float array (training weight per selected example), gamma=CRAIG-style weights
(mass each selected point represents, sums to N for coverage methods), order=greedy order info).

ctx (built once from a warm-up model on the full training set):
  feat      (N,d) selection features (default: last-layer gradient proxy softmax(p) - onehot(y))
  probs     (N,C) warm-up softmax outputs
  y         (N,) labels
  cluster   (N,) SPARE-inferred cluster id (global), power (N,) SPARE sampling power
  g         (N,) TRUE group ids  -- only used by the oracle methods and for diagnostics
"""
import numpy as np

from data import NUM_CLASSES
from selection.facility_location import facility_location


def per_class_budget(y, frac):
    return {c: int(round(frac * (y == c).sum())) for c in range(NUM_CLASSES)}


def allocate(sizes, k, rule):
    """Partition-matroid budgets: split k over cells with sizes `sizes` according to rule
    (proportional / equal / sqrt), capping each cell at its size and water-filling the rest."""
    sizes = np.asarray(sizes, dtype=np.float64)
    k = int(min(k, sizes.sum()))
    if rule == "proportional":
        base = sizes
    elif rule == "equal":
        base = np.ones_like(sizes)
    elif rule == "sqrt":
        base = np.sqrt(sizes)
    else:
        raise ValueError(rule)
    alloc = np.zeros(len(sizes), dtype=np.int64)
    active = sizes > 0
    remaining = k
    while remaining > 0 and active.any():
        share = base * active
        share = share / share.sum() * remaining
        add = np.minimum(np.floor(share).astype(np.int64), (sizes - alloc).astype(np.int64))
        if add.sum() == 0:  # distribute leftovers one by one to largest fractional shares
            order = np.argsort(-(share - np.floor(share)))
            for i in order:
                if remaining == 0:
                    break
                if active[i] and alloc[i] < sizes[i]:
                    alloc[i] += 1
                    remaining -= 1
            break
        alloc += add
        remaining -= int(add.sum())
        active = active & (alloc < sizes)
    return alloc


def _out(idx, gamma, weights=None, **info):
    idx = np.asarray(idx, dtype=np.int64)
    gamma = np.asarray(gamma, dtype=np.float64)
    return dict(idx=idx, gamma=gamma, weights=gamma.copy() if weights is None else np.asarray(weights, float),
                **info)


def spare_factor(ctx, idx):
    """SPARE upsampling factor 1/|inferred cluster|^p evaluated on full-data cluster sizes."""
    sizes = ctx["cluster_sizes"] if "cluster_sizes" in ctx else np.bincount(ctx["cluster"])
    return 1.0 / sizes[ctx["cluster"][idx]] ** ctx["power"][idx]


# ------------------------------------------------------------------ methods
def random_sel(ctx, frac, seed=0, **kw):
    rng = np.random.RandomState(seed)
    y = ctx["y"]
    idx, gamma = [], []
    for c, k in per_class_budget(y, frac).items():
        pool = np.where(y == c)[0]
        pick = rng.choice(pool, k, replace=False)
        idx.append(pick)
        gamma.append(np.full(k, len(pool) / k))
    return _out(np.concatenate(idx), np.concatenate(gamma))


def craig(ctx, frac, seed=0, fl_method="lazy", weighted=True, **kw):
    y, F = ctx["y"], ctx["feat"]
    idx, gamma, rank = [], [], []
    for c, k in per_class_budget(y, frac).items():
        pool = np.where(y == c)[0]
        sel, gm, _ = facility_location(F[pool], k, fl_method, seed=seed)
        idx.append(pool[sel])
        gamma.append(gm)
        rank.append(np.arange(len(sel)) / max(len(sel) - 1, 1))  # normalised greedy rank
    idx, gamma, rank = map(np.concatenate, (idx, gamma, rank))
    return _out(idx, gamma, None if weighted else np.ones_like(gamma), rank=rank)


def craig_unweighted(ctx, frac, seed=0, **kw):
    return craig(ctx, frac, seed, weighted=False, **kw)


def epic_filter(ctx, frac, seed=0, fl_method="lazy", **kw):
    """EPIC-style isolation filter: per class pick k=frac*n medoids by facility location (k-medoids
    proxy), assign every point to its nearest medoid and flag medoids whose cluster has size 1
    (isolated gradients). Returns indices of dropped (isolated) points."""
    y, F = ctx["y"], ctx["feat"]
    dropped = []
    for c, k in per_class_budget(y, frac).items():
        pool = np.where(y == c)[0]
        sel, gm, _ = facility_location(F[pool], k, fl_method, seed=seed)
        dropped.append(pool[sel[gm <= 1]])
    return np.concatenate(dropped)


def epic(ctx, frac, seed=0, fl_method="lazy", iters=3, **kw):
    """EPIC-style selection at a matched budget: facility location per class; drop medoids that
    represent only themselves (cluster size 1) from the ground set; re-run on the remaining points
    (up to `iters` times). Weights = cluster sizes over the non-dropped ground set."""
    y, F = ctx["y"], ctx["feat"]
    idx, gamma, all_dropped = [], [], []
    for c, k in per_class_budget(y, frac).items():
        pool = np.where(y == c)[0]
        mask = np.ones(len(pool), dtype=bool)
        for it in range(iters):
            sel, gm, _ = facility_location(F[pool], k, fl_method, seed=seed, ground_mask=mask)
            iso = sel[gm <= 1]
            if len(iso) == 0 or it == iters - 1:
                break
            mask[iso] = False
            all_dropped.append(pool[iso])
        idx.append(pool[sel])
        gamma.append(gm)
    dropped = np.concatenate(all_dropped) if all_dropped else np.zeros(0, dtype=np.int64)
    return _out(np.concatenate(idx), np.concatenate(gamma), dropped=dropped)


def el2n(ctx, frac, seed=0, hard=True, **kw):
    y, P = ctx["y"], ctx["probs"]
    score = np.linalg.norm(P - np.eye(P.shape[1])[y], axis=1) if "el2n" not in ctx else ctx["el2n"]
    idx, gamma = [], []
    for c, k in per_class_budget(y, frac).items():
        pool = np.where(y == c)[0]
        o = np.argsort(-score[pool]) if hard else np.argsort(score[pool])
        idx.append(pool[o[:k]])
        gamma.append(np.full(k, len(pool) / max(k, 1)))
    return _out(np.concatenate(idx), np.concatenate(gamma))


def el2n_hard(ctx, frac, seed=0, **kw):
    return el2n(ctx, frac, seed, hard=True)


def el2n_easy(ctx, frac, seed=0, **kw):
    return el2n(ctx, frac, seed, hard=False)


def group_constrained_fl(ctx, frac, seed=0, alloc="proportional", oracle=False, spare_weight=True,
                         fl_method="lazy", within="fl", weight_mode="default", **kw):
    """Ours (GC-FL): partition matroid over (class, inferred cluster) cells; per-class budget
    frac*n_c split across the class's cells by `alloc`; greedy facility location inside each cell;
    weight = CRAIG cell-local gamma x SPARE upsampling 1/|cell|^p.
    oracle=True uses the TRUE groups as cells (upper bound) with p = 1.
    within="random": stratified-random baseline -- same matroid budgets, uniform random points inside
    each cell, gamma = |cell|/k_cell.
    weight_mode (ablations, final report):
      "default"  -- as above;
      "cellunif" -- keep the selection but replace the facility-location medoid weights by the uniform
                    |cell|/k_cell (stratified random's weights), times SPARE's factor: isolates selection vs weights;
      "uniform"  -- every selected point gets weight 1: the quota alone is the only debiasing ("selection as
                    data balancing", the team's original hypothesis)."""
    y, F = ctx["y"], ctx["feat"]
    rng = np.random.RandomState(seed)
    cells = ctx["g"] if oracle else ctx["cluster"]
    idx, gamma, w = [], [], []
    for c, k in per_class_budget(y, frac).items():
        cell_ids = np.unique(cells[y == c])
        pools = [np.where((y == c) & (cells == cid))[0] for cid in cell_ids]
        sizes = [len(p) for p in pools]
        ks = allocate(sizes, k, alloc)
        for pool, kk in zip(pools, ks):
            if kk == 0:
                continue
            if within == "fl":
                sel, gm, _ = facility_location(F[pool], kk, fl_method, seed=seed)
            else:
                sel = rng.choice(len(pool), kk, replace=False)
                gm = np.full(kk, len(pool) / kk)
            if weight_mode == "cellunif":
                gm = np.full(kk, len(pool) / kk)
            idx.append(pool[sel])
            gamma.append(gm)
            p = 1.0 if oracle else ctx["power"][pool[0]]
            # SPARE upsampling 1/|cell|^p; federated clients pass GLOBAL cluster sizes via ctx["cluster_sizes"]
            size = len(pool)
            if not oracle and "cluster_sizes" in ctx:
                size = ctx["cluster_sizes"][cells[pool[0]]]
            elif oracle and "group_sizes" in ctx:
                size = ctx["group_sizes"][cells[pool[0]]]
            w.append(gm / size ** p if spare_weight else gm)
    w = np.concatenate(w)
    if weight_mode == "uniform":
        w = np.ones_like(w)
    return _out(np.concatenate(idx), np.concatenate(gamma), w)


def with_spare(base):
    """SPARE upsampling applied *after* selection: weight = gamma_j x 1/|inferred cluster(j)|^p."""
    def f(ctx, frac, seed=0, **kw):
        o = base(ctx, frac, seed, **kw)
        o["weights"] = o["gamma"] * spare_factor(ctx, o["idx"])
        return o
    return f


METHODS = {
    "random": random_sel,
    "random+spare": with_spare(random_sel),
    "craig": craig,
    "craig_unweighted": craig_unweighted,
    "craig+spare": with_spare(craig),
    "epic": epic,
    "epic+spare": with_spare(epic),
    "el2n_hard": el2n_hard,
    "el2n_easy": el2n_easy,
    "gcfl_prop": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="proportional", **kw),
    "gcfl_equal": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="equal", **kw),
    "gcfl_sqrt": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="sqrt", **kw),
    "strat_random_prop": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="proportional",
                                                                               within="random", **kw),
    "strat_random_equal": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="equal",
                                                                                within="random", **kw),
    "strat_random_sqrt": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="sqrt",
                                                                               within="random", **kw),
    "gcfl_equal_noup": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="equal",
                                                                             spare_weight=False, **kw),
    "gcfl_equal_cellunif": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="equal",
                                                                                 weight_mode="cellunif", **kw),
    "gcfl_equal_unw": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="equal",
                                                                            weight_mode="uniform", **kw),
    "strat_random_equal_unw": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="equal",
                                                                                    within="random",
                                                                                    weight_mode="uniform", **kw),
    "oracle_gcfl": lambda ctx, frac, seed=0, **kw: group_constrained_fl(ctx, frac, seed, alloc="equal",
                                                                         oracle=True, **kw),
}
