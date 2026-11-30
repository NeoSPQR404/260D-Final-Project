"""SpuCoMNIST loading (via the real `spuco` package) + group utilities.

The `spuco` dataset is slow to build (per-image background painting in Python), so we
build each (correlation, split) once and cache it as uint8 tensors under data/cache/.

Group id g = y * 5 + s, where y is the class (digit pair) and s is the background colour.
An example is in a *minority* group iff s != y.
Group labels are only used for evaluation / model selection / oracle baselines.
"""
import os
import random

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(ROOT, "data", "cache")
NUM_CLASSES = 5
NUM_GROUPS = 25
CLASSES = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    # NOTE: MPS crashes with torch 2.15 on macOS 14.3 (MPSNDArray selector error); opt in via USE_MPS=1.
    if os.environ.get("USE_MPS") == "1" and torch.backends.mps.is_available():
        return torch.device("mps")
    torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "2")))
    return torch.device("cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _build(corr, split, data_seed=0):
    import matplotlib
    import matplotlib.cm as cm
    if not hasattr(cm, "get_cmap"):  # spuco uses an API removed in matplotlib>=3.9
        cm.get_cmap = lambda name: matplotlib.colormaps[name]
    from spuco.datasets import SpuCoMNIST, SpuriousFeatureDifficulty
    from spuco.utils.random_seed import set_seed as spuco_set_seed
    spuco_set_seed(data_seed)  # spuco seeds torch/np/random internally from this
    ds = SpuCoMNIST(
        root=os.path.join(ROOT, "data", "mnist"),
        spurious_feature_difficulty=SpuriousFeatureDifficulty.MAGNITUDE_LARGE,
        spurious_correlation_strength=corr,
        classes=CLASSES,
        split=split,
    )
    ds.initialize()
    X = torch.stack([ds.data.X[i] for i in range(len(ds.data.X))])  # float in [0,1], (N,3,28,28)
    X = (X * 255).round().clamp(0, 255).to(torch.uint8)
    y = torch.tensor(ds.data.labels, dtype=torch.long)
    s = torch.tensor(ds.spurious, dtype=torch.long)
    return {"X": X, "y": y, "s": s}


def load_split(corr, split, data_seed=0):
    """Returns dict with X(uint8 N,3,28,28), y, s, g, minority (bool)."""
    os.makedirs(CACHE, exist_ok=True)
    f = os.path.join(CACHE, f"spucomnist_c{corr}_{split}_ds{data_seed}.pt")
    if not os.path.exists(f):
        d = _build(corr, split, data_seed)
        torch.save(d, f)
    d = torch.load(f)
    d["g"] = d["y"] * NUM_CLASSES + d["s"]
    d["minority"] = d["s"] != d["y"]
    return d


def load_all(corr=0.95, data_seed=0):
    return {sp: load_split(corr, sp, data_seed) for sp in ["train", "val", "test"]}


def to_device(d, device):
    """Move a split to device; X converted to float once."""
    out = dict(d)
    out["Xf"] = d["X"].to(device).float().div_(255.0)
    for k in ["y", "s", "g"]:
        out[k] = d[k].to(device)
    return out


def group_counts(g, mask=None):
    g = g.cpu()
    if mask is not None:
        g = g[mask.cpu()]
    return torch.bincount(g, minlength=NUM_GROUPS)


if __name__ == "__main__":
    import sys
    corr = float(sys.argv[1]) if len(sys.argv) > 1 else 0.95
    for sp in ["train", "val", "test"]:
        d = load_split(corr, sp)
        gc = group_counts(d["g"]).view(5, 5)
        print(sp, "N=", len(d["y"]), "minority frac=%.4f" % d["minority"].float().mean().item())
        print(gc)
