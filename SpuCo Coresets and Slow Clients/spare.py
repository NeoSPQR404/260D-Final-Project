"""SPARE-style group inference (Yang et al., AISTATS 2024), central and federated.

Central: per-class k-means on the softmax outputs of an early (warm-up) model, k chosen by
silhouette score in [2, max_k] (as in spuco.group_inference.SpareInference); sampling weight of
an example in inferred cluster c is 1/|c|^p, where p = high_power (2) if the class's silhouette
is below `sil_threshold` (0.9) and 1 otherwise (spuco's rule).

Federated: Lloyd's iterations where each client only sends per-centroid sums and counts.
k is chosen by a *simplified* silhouette (a_i, b_i measured to centroids), which is also
computable from per-client sums -- see fl/ for usage.
"""
import numpy as np
import torch
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from data import NUM_CLASSES


def infer_clusters(probs, y, k=-1, max_k=5, seed=0, sil_threshold=0.9, high_power=2, sil_sample=4000):
    """probs: (N,C) cpu tensor, y: (N,) cpu tensor.
    Returns dict: cluster (N,) global cluster id, cluster_class (list), power (N,) float,
    sil (per class), k (per class)."""
    probs = probs.cpu().numpy().astype(np.float64)
    y = y.cpu().numpy()
    N = len(y)
    cluster = np.zeros(N, dtype=np.int64)
    power = np.ones(N)
    sil_c, k_c, cluster_class = [], [], []
    rng = np.random.RandomState(seed)
    nxt = 0
    for c in range(NUM_CLASSES):
        idx = np.where(y == c)[0]
        Z = probs[idx]
        sub = idx if len(idx) <= sil_sample else None
        sub_i = np.arange(len(idx)) if len(idx) <= sil_sample else rng.choice(len(idx), sil_sample, replace=False)
        best = None
        ks = [k] if k > 0 else list(range(2, max_k + 1))
        for kk in ks:
            km = KMeans(n_clusters=kk, n_init=10, random_state=seed).fit(Z)
            lab = km.labels_
            if len(np.unique(lab[sub_i])) < 2:
                s = -1.0
            else:
                s = silhouette_score(Z[sub_i], lab[sub_i])
            if best is None or s > best[0]:
                best = (s, kk, lab)
        s, kk, lab = best
        sil_c.append(float(s))
        k_c.append(int(kk))
        cluster[idx] = lab + nxt
        cluster_class += [c] * kk
        power[idx] = high_power if s < sil_threshold else 1.0
        nxt += kk
    return {"cluster": torch.from_numpy(cluster), "power": torch.from_numpy(power).float(),
            "sil": sil_c, "k": k_c, "cluster_class": cluster_class}


def spare_weights(cluster, power, sizes=None):
    """Per-example upsampling weight 1/|cluster|^p. `sizes` (per cluster id) defaults to counts in `cluster`."""
    cluster = cluster.long()
    if sizes is None:
        sizes = torch.bincount(cluster).float()
    return 1.0 / sizes[cluster].clamp(min=1) ** power


def cluster_purity(cluster, g):
    """Fraction of examples whose inferred cluster's majority true group equals their group,
    and for each true minority group the fraction of its examples that land in a cluster where
    minority examples are the majority ("minority recall")."""
    cluster = cluster.long().cpu()
    g = g.long().cpu()
    nc = int(cluster.max()) + 1
    tab = torch.zeros(nc, 25)
    tab.index_put_((cluster, g), torch.ones(len(g)), accumulate=True)
    purity = tab.max(1).values.sum().item() / len(g)
    return purity, tab


# ---------------------------------------------------------------- federated k-means
def kmeanspp_init(Z, k, rng):
    """k-means++ on a (small) pooled sample Z (numpy)."""
    cent = [Z[rng.randint(len(Z))]]
    for _ in range(1, k):
        d2 = np.min(((Z[:, None, :] - np.array(cent)[None]) ** 2).sum(-1), axis=1)
        p = d2 / d2.sum() if d2.sum() > 0 else None
        cent.append(Z[rng.choice(len(Z), p=p)])
    return np.array(cent)


def federated_kmeans(client_Z, client_y, k=-1, max_k=5, iters=30, seed=0, init_per_client=50,
                     sil_threshold=0.9, high_power=2):
    """client_Z: list of (n_k,C) numpy arrays (global-model softmax outputs on client k's data);
    client_y: list of label arrays. Server only ever sees: (i) for initialisation, a small random
    sample of `init_per_client` output vectors per client and class (documented relaxation; could be
    replaced by a DP/secure k-means++), (ii) per-centroid sums and counts, (iii) per-centroid sums of
    simplified-silhouette values.
    Returns centroids per class (list of (k_c,C) arrays), per-class power, per-class simplified
    silhouette and global cluster sizes."""
    rng = np.random.RandomState(seed)
    out = {"centroids": [], "power": [], "sil": [], "k": [], "sizes": []}
    for c in range(NUM_CLASSES):
        Zc = [Z[y == c] for Z, y in zip(client_Z, client_y)]
        pool = np.concatenate([z[rng.choice(len(z), min(init_per_client, len(z)), replace=False)]
                               for z in Zc if len(z) > 0])
        best = None
        for kk in ([k] if k > 0 else range(2, max_k + 1)):
            cent = kmeanspp_init(pool, kk, rng)
            for _ in range(iters):
                sums = np.zeros_like(cent)
                cnts = np.zeros(kk)
                for z in Zc:  # client-side computation; only sums/counts leave the client
                    if len(z) == 0:
                        continue
                    a = ((z[:, None, :] - cent[None]) ** 2).sum(-1).argmin(1)
                    np.add.at(sums, a, z)
                    cnts += np.bincount(a, minlength=kk)
                new = np.where(cnts[:, None] > 0, sums / np.maximum(cnts[:, None], 1), cent)
                if np.allclose(new, cent, atol=1e-7):
                    cent = new
                    break
                cent = new
            # simplified silhouette, aggregated as a sum + count
            ssum, n = 0.0, 0
            for z in Zc:
                if len(z) == 0:
                    continue
                d = np.sqrt(((z[:, None, :] - cent[None]) ** 2).sum(-1))
                ds = np.sort(d, 1)
                a, b = ds[:, 0], ds[:, 1]
                ssum += np.sum((b - a) / np.maximum(np.maximum(a, b), 1e-12))
                n += len(z)
            s = ssum / max(n, 1)
            if best is None or s > best[0]:
                best = (s, kk, cent, cnts)
        s, kk, cent, cnts = best
        out["centroids"].append(cent)
        out["sil"].append(float(s))
        out["k"].append(int(kk))
        out["power"].append(high_power if s < sil_threshold else 1.0)
        out["sizes"].append(cnts)
    return out


def assign_to_centroids(Z, y, fk):
    """Client-side: map local examples to global cluster ids (class offset + nearest centroid).
    Returns (cluster ids, per-example power, global size array indexed by cluster id)."""
    offsets = np.cumsum([0] + fk["k"][:-1])
    cl = np.zeros(len(y), dtype=np.int64)
    pw = np.ones(len(y))
    for c in range(NUM_CLASSES):
        m = y == c
        if m.sum() == 0:
            continue
        d = ((Z[m][:, None, :] - fk["centroids"][c][None]) ** 2).sum(-1)
        cl[m] = d.argmin(1) + offsets[c]
        pw[m] = fk["power"][c]
    sizes = np.concatenate(fk["sizes"])
    return cl, pw, sizes
