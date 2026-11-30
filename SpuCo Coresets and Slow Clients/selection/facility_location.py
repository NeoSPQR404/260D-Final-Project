"""Facility location f(S) = sum_i max_{j in S} (d_max - ||x_i - x_j||), maximised greedily.

Pure torch (CPU) implementation:
  * lazy greedy  (exact greedy via a max-heap of stale upper bounds; Minoux 1978)
  * stochastic greedy (Mirzasoleiman et al. 2015): each step evaluates a random sample of
    (n/k) log(1/eps) candidates; (1 - 1/e - eps) approximation in expectation.
Returns the selection in greedy order, CRAIG weights gamma_j = #points whose nearest selected
medoid is j, and the assignment of every point.
"""
import heapq
import math

import numpy as np
import torch


def pairwise_sim(X):
    X = torch.as_tensor(X, dtype=torch.float32)
    D = torch.cdist(X, X)
    dmax = D.max().item() + 1e-6
    return dmax - D, D


def _assign(D, sel):
    a = D[:, sel].argmin(1)
    gamma = torch.bincount(a, minlength=len(sel)).float()
    return a, gamma


def lazy_greedy(S, k):
    n = S.shape[0]
    cur = torch.zeros(n)
    gains = S.sum(0)  # cur = 0 and S >= 0
    heap = [(-g, j) for j, g in enumerate(gains.tolist())]
    heapq.heapify(heap)
    sel = []
    chosen = np.zeros(n, dtype=bool)
    while len(sel) < k and heap:
        negub, j = heapq.heappop(heap)
        if chosen[j]:
            continue
        g = (S[j] - cur).clamp(min=0).sum().item()  # S symmetric: column j == row j
        if not heap or g >= -heap[0][0] - 1e-9:
            sel.append(j)
            chosen[j] = True
            cur = torch.maximum(cur, S[j])
        else:
            heapq.heappush(heap, (-g, j))
    return sel


def stochastic_greedy(S, k, eps=0.01, seed=0):
    n = S.shape[0]
    gen = torch.Generator().manual_seed(seed)
    s = min(n, max(1, int(math.ceil(n / max(k, 1) * math.log(1 / eps)))))
    cur = torch.zeros(n)
    avail = torch.ones(n, dtype=torch.bool)
    sel = []
    for _ in range(k):
        cand = torch.nonzero(avail).squeeze(1)
        if len(cand) > s:
            cand = cand[torch.randperm(len(cand), generator=gen)[:s]]
        g = (S[cand] - cur[None]).clamp(min=0).sum(1)
        j = cand[g.argmax()].item()
        sel.append(j)
        avail[j] = False
        cur = torch.maximum(cur, S[j])
    return sel


def facility_location(X, k, method="lazy", eps=0.01, seed=0, ground_mask=None):
    """X: (n,d) features. Returns (sel indices in greedy order [np], gamma [np], assignment [np]).
    ground_mask: optional bool mask; points outside the mask are neither candidates nor covered."""
    X = torch.as_tensor(X, dtype=torch.float32)
    n = X.shape[0]
    if ground_mask is not None:
        base = np.where(ground_mask)[0]
        sel, gamma, a = facility_location(X[base], k, method, eps, seed)
        return base[sel], gamma, base[sel][a]
    k = int(min(k, n))
    if k <= 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0), np.full(n, -1)
    S, D = pairwise_sim(X)
    if method == "lazy":
        sel = lazy_greedy(S, k)
    elif method == "stochastic":
        sel = stochastic_greedy(S, k, eps, seed)
    else:
        raise ValueError(method)
    a, gamma = _assign(D, sel)
    return np.array(sel, dtype=np.int64), gamma.numpy(), a.numpy()
