"""Build SpuCoMNIST training splits for extra correlation strengths (seeded spuco draw, data_seed 0).
Validation and test splits do not depend on the correlation, so every run reuses our cached ones."""
import os, sys, torch
sys.path.insert(0, "../spuco_fl")
import fl_spuco  # applies the matplotlib shim
from spuco.datasets import SpuCoMNIST, SpuriousFeatureDifficulty
from spuco.utils import set_seed
for st in [float(x) for x in sys.argv[1:]]:
    f = f"../data/cache/spucomnist_train_large_{st}_seed0.pt"
    if os.path.exists(f):
        continue
    set_seed(0)
    ds = SpuCoMNIST(root="../data", spurious_feature_difficulty=SpuriousFeatureDifficulty.MAGNITUDE_LARGE,
                    classes=fl_spuco.CLASSES, split="train", spurious_correlation_strength=st, download=False)
    ds.initialize()
    X = torch.stack([ds[i][0] for i in range(len(ds))]).float()
    y, s = torch.tensor(ds.labels), torch.tensor(ds.spurious)
    torch.save((X, y, s), f)
    print(st, len(y), "minority", int((y != s).sum()), flush=True)
