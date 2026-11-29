"""
spuco_data.py -- download MNIST and build the SpuCoMNIST tensors used by spuco_fl_experiments.ipynb

Steps
  1. download_mnist(root) : fetch the 4 raw MNIST files into <root>/MNIST/raw/, trying several mirrors in turn;
                            check each file's MD5 against the official value; un-gzip it.
  2. load_data(root, ...) : build SpuCoMNIST (train / val / test) and cache each split as one tensor file
                            <root>/cache/spucomnist_<split>_<tag>.pt holding (X, y, s). Later calls just load the cache.

Two ways to build the dataset (argument `colours`)
  "ours"   (default; LARGE magnitude, correlation 0.995 or 0.95 only): rebuilds, bit for bit, the exact draw used in
           our experiments. The background colour of every image is stored in this file (OUR_COLOURS, 13 KB) and
           painted onto the MNIST digits exactly as spuco does it.
  "seeded" : a fresh draw made by the spuco library with a fixed seed (spuco.utils.set_seed(data_seed)).
           Use it for any other correlation / difficulty. NOTE: without set_seed, spuco draws a *random* seed on
           every build, so two unseeded builds give different colour assignments. That is why we ship our colours.

Command line
  python spuco_data.py --root data                            # download + build our 0.995 and 0.95 datasets
  python spuco_data.py --root data --colours seeded --strengths 0.9 0.965
  python spuco_data.py --root data --download-only

SpuCoMNIST in one paragraph
  5 classes y in {0..4}, each a pair of digits {2y, 2y+1}. The spurious attribute s in {0..4} is a background colour
  (5 hues of the HSV colour map) painted on the zero pixels of the digit image; MAGNITUDE_LARGE paints the whole
  background:   X_rgb = background(colour[s]) * 1[X_gray == 0] + X_gray.
  Training split: in each class a fraction rho ("spurious correlation strength") gets s = y (majority groups); the
  rest are spread evenly over the other 4 colours (minority groups, s != y). Validation and test: colours uniform,
  so the 25 groups (y, s) are about equally frequent. Fixed splits: 48,004 train / 11,996 val (held out of MNIST
  train) / 10,000 test.
"""
import argparse, base64, gzip, hashlib, os, shutil, sys, urllib.request, zlib

import numpy as np
import matplotlib, matplotlib.cm
if not hasattr(matplotlib.cm, "get_cmap"):        # spuco 2.0.3 calls matplotlib.cm.get_cmap, removed in matplotlib 3.9
    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap

# official file names and MD5 checksums (the same ones torchvision checks)
MNIST_FILES = {
    "train-images-idx3-ubyte.gz": "f68b3c2dcbeaaa9fbdd348bbdeb94873",
    "train-labels-idx1-ubyte.gz": "d53e105ee54ea40749a09fcbcd1e9432",
    "t10k-images-idx3-ubyte.gz": "9fb629c4189551a2d022fa330f9573f3",
    "t10k-labels-idx1-ubyte.gz": "ec29112dd5afa0611ce80d1b7f02629c",
}
MIRRORS = [
    "https://ossci-datasets.s3.amazonaws.com/mnist/",          # torchvision's primary mirror
    "https://raw.githubusercontent.com/fgnt/mnist/master/",     # GitHub copy of the original files
    "http://yann.lecun.com/exdb/mnist/",                        # original site (often rate-limited)
]
CLASSES = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
K = 5

# Background-colour offsets d = (s - y) mod 5 of the SpuCoMNIST draw used in our experiments,
# 3 base-5 digits per byte, zlib-compressed, base64. Decoded by _decode_colours().
OUR_COLOURS = {
    "train_0.995": (48004, (
        "eNrtW7uVxCAMFGASEhIS3nVBG7RBEVf+Bhf7zEc/8Cpde8FCGo1GNsCzubsfAvRaAVlL9EsE8hUq7Gxt5OL4fMkl9SCZMLAKp5NFg3kA"
        "Z+5O2vYjVVd0XXP4MRyIozcYrgMwE76kCHsFQGc147GD06z0e/0tZoT5jLi5fY6DyaIWV05yLw9k+8jd2zWI9Mw90UN0V8eV//LdfLEd"
        "DTp2LUPin4N+ZChC6EwrNd2iP7MBdsAHxHZZ4qgziokZP+CiT16o6hUlyy2ANZrNWGRFwRPRBikmFEFHm0WeJ5Jyb70JN3NE85yFAKbO"
        "YI1df6wg37VQpEwAbXQsLpU+z1jKvqJGr86fMXEg4MSxW1dAIk5qKekm0todlZJ4lG/CkjUqHqMoBKSC4iQrVFtQDSJ77ZcQggMtG8jI"
        "3MjyCN+p209BQQdOBa1Vw/sa4zvJA+wALTivfwAwUDdhTBU1gxKL6vRjgKNHigmPZ/tduTFwDYwuKrTOK7hRT1axTrD0DmhrU3B4Men1"
        "TctcwEwkbhtJpzSEa9rRIwpGp/rVigzYtvEl9tWI/S1vC4jyg2OZFxotQxSls1JpYKsPYO44TuWdAnBeJWdKgjco9O0vgvdqD7m5tgy9"
        "ukmjbTcRWOxdxbMnvBAO2j+ReeNb+ghtQdyxXLTtZT7xqlFUs4pIwgw/1gYYdw=="
    )),
    "train_0.95": (48004, (
        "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"
    )),
    "val": (11996, (
        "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"
        "uNL2D9LUzhQ="
    )),
    "test": (10000, (
        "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"
    )),
}


# ------------------------------------------------------------------------------------------------------- download
def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download_mnist(root):
    """Download (if needed), verify and unpack the 4 MNIST files into <root>/MNIST/raw/."""
    raw = os.path.join(root, "MNIST", "raw")
    os.makedirs(raw, exist_ok=True)
    for name, md5 in MNIST_FILES.items():
        gz = os.path.join(raw, name)
        if not (os.path.exists(gz) and _md5(gz) == md5):
            for base in MIRRORS:
                try:
                    print(f"downloading {name} from {base} ...", flush=True)
                    with urllib.request.urlopen(base + name, timeout=60) as r, open(gz + ".part", "wb") as f:
                        shutil.copyfileobj(r, f)
                    if _md5(gz + ".part") != md5:
                        raise IOError("MD5 mismatch")
                    os.replace(gz + ".part", gz)
                    break
                except Exception as e:                      # try the next mirror
                    print(f"  failed ({e})", flush=True)
                    if os.path.exists(gz + ".part"):
                        os.remove(gz + ".part")
            else:
                sys.exit(f"Could not download {name}. Download it by hand from any mirror above, put it in {raw}/ "
                         f"and run this script again (expected MD5 {md5}).")
        out = gz[:-3]
        if not os.path.exists(out):                         # torchvision reads the un-gzipped files
            with gzip.open(gz, "rb") as fi, open(out, "wb") as fo:
                shutil.copyfileobj(fi, fo)
        print(f"ok  {name}  md5 {md5}")
    return raw


# ------------------------------------------------------------------------------------------- building the dataset
def _decode_colours(key):
    """OUR_COLOURS[key] -> colour offsets d in {0..4} (s = (y + d) mod 5) for every image of that split."""
    n, b64 = OUR_COLOURS[key]
    packed = np.frombuffer(zlib.decompress(base64.b64decode("".join(b64))), np.uint8)
    d = np.stack([packed // 25, (packed // 5) % 5, packed % 5], 1).reshape(-1)
    return d[:n].astype(np.int64)


def _gray_splits(root):
    """MNIST digits in the exact order spuco uses -> {split: (X_rgb float32 [N,3,28,28] in [0,1], y class)}.
    train = MNIST train without spuco's fixed validation indices; val = those indices in spuco's order; test = MNIST
    test. X = ToTensor (uint8/255) repeated over 3 channels, as spuco's GrayscaleToRGBTransform does."""
    import torch, torchvision
    from spuco.datasets.spuco_mnist_config import config
    tr = torchvision.datasets.MNIST(root, train=True, download=False)
    te = torchvision.datasets.MNIST(root, train=False, download=False)
    val_idx = list(config["val"])
    val_set = set(val_idx)
    tr_idx = [i for i in range(len(tr.targets)) if i not in val_set]
    rgb = lambda imgs: imgs.float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
    out = {}
    for split, ds, idx in (("train", tr, tr_idx), ("val", tr, val_idx), ("test", te, list(range(len(te.targets))))):
        idx = torch.tensor(idx)
        out[split] = (rgb(ds.data[idx]), (ds.targets[idx] // 2).long())
    return out


def _paint(X, s, difficulty="large"):
    """X_rgb = background(colour[s]) * 1[X == 0] + X, using spuco's own colours and background function."""
    import torch
    from spuco.datasets.spuco_mnist import SpuCoMNIST, ColourMap
    colours = SpuCoMNIST.init_colors(type("C", (), {"classes": CLASSES})(), ColourMap.HSV)
    out = X.clone()
    for c in range(K):
        m = s == c
        if m.any():
            bg = SpuCoMNIST.create_background(_difficulty(difficulty), colours[c])
            out[m] = bg * (X[m] == 0) + X[m]
    return out


def _difficulty(name):
    from spuco.datasets import SpuriousFeatureDifficulty
    return {"large": SpuriousFeatureDifficulty.MAGNITUDE_LARGE,
            "medium": SpuriousFeatureDifficulty.MAGNITUDE_MEDIUM,
            "small": SpuriousFeatureDifficulty.MAGNITUDE_SMALL}[name]


def load_data(root, difficulty="large", strength=0.995, colours="ours", data_seed=0, cache_dir=None):
    """Returns {'train','val','test'} -> (X float32 [N,3,28,28], y int64 [N], s int64 [N]).
    colours="ours": exact rebuild of our draw (LARGE, strength 0.995 or 0.95). colours="seeded": spuco build with
    spuco.utils.set_seed(data_seed). Only the training split depends on `strength`."""
    import torch
    if colours == "ours" and (difficulty != "large" or f"train_{strength}" not in OUR_COLOURS):
        raise ValueError("colours='ours' exists only for difficulty='large', strength 0.995 or 0.95; "
                         "use colours='seeded' for other settings")
    cache_dir = cache_dir or os.path.join(root, "cache")
    os.makedirs(cache_dir, exist_ok=True)
    mode = "ours" if colours == "ours" else f"seed{data_seed}"
    files = {sp: os.path.join(cache_dir, f"spucomnist_{sp}_{difficulty}" + (f"_{strength}" if sp == "train" else "")
                              + f"_{mode}.pt") for sp in ("train", "val", "test")}
    if not all(os.path.exists(f) for f in files.values()):
        if colours == "ours":
            gray = _gray_splits(root)
            for sp, (X, y) in gray.items():
                if os.path.exists(files[sp]):
                    continue
                s = (y + torch.from_numpy(_decode_colours(f"train_{strength}" if sp == "train" else sp))) % K
                torch.save((_paint(X, s, difficulty), y, s), files[sp])
        else:
            from spuco.datasets import SpuCoMNIST
            from spuco.utils import set_seed
            for sp in ("train", "val", "test"):
                if os.path.exists(files[sp]):
                    continue
                set_seed(data_seed)                          # without this, spuco picks a random seed each build
                kw = dict(root=root, spurious_feature_difficulty=_difficulty(difficulty), classes=CLASSES, split=sp,
                          download=False)
                if sp == "train":
                    kw["spurious_correlation_strength"] = strength
                ds = SpuCoMNIST(**kw)
                ds.initialize()
                X = torch.stack([ds[i][0] for i in range(len(ds))]).float()
                torch.save((X, torch.tensor(ds.labels), torch.tensor(ds.spurious)), files[sp])
    return {sp: torch.load(f) for sp, f in files.items()}


def describe(data):
    """Print split sizes and how many examples fall in minority groups (s != y)."""
    for split, (X, y, s) in data.items():
        n_min = int((y != s).sum())
        print(f"{split:5s}: {len(y):6d} images {tuple(X.shape[1:])}, minority-group examples {n_min:5d} "
              f"({n_min / len(y):.1%}), share with s = y: {1 - n_min / len(y):.4f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default="data")
    ap.add_argument("--difficulty", default="large", choices=["large", "medium", "small"])
    ap.add_argument("--strengths", type=float, nargs="+", default=[0.995, 0.95])
    ap.add_argument("--colours", default="ours", choices=["ours", "seeded"])
    ap.add_argument("--data-seed", type=int, default=0)
    ap.add_argument("--download-only", action="store_true")
    a = ap.parse_args()
    download_mnist(a.root)
    if not a.download_only:
        for st in a.strengths:
            print(f"\nSpuCoMNIST difficulty={a.difficulty} correlation={st} colours={a.colours}")
            describe(load_data(a.root, a.difficulty, st, colours=a.colours, data_seed=a.data_seed))
