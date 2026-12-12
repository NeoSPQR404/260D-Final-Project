"""Reference reproduction with the spuco library itself (no code of ours in the training loop).

SpuCoMNIST, MAGNITUDE_LARGE, spurious correlation 0.995, LeNet, SGD momentum 0.9, batch 32, early stopping on
validation worst-group accuracy (the balanced val split), as in the SpuCo paper (arXiv 2306.11957v1, App. C.3):
  ERM   : lr 1e-3, wd 1e-2                     -> paper: WG 0.0 +- 0.0, avg 99.5 +- 0.0
  SPARE : lr 1e-2, wd 1e-2, inference epoch 1  -> paper: WG 78.6 +- 4.6, avg 97.2 +- 0.6
The SPARE inference model follows the authors' quickstart notebook (lr 1e-3, wd 1e-2, 1 epoch, max 5 clusters,
silhouette threshold 0.9 -> sampling power 1 or 2).

The paper's SPARE lr (1e-2) makes the model collapse to one class (val balanced accuracy 20% for 11 epochs, in
this library and in our port), so SPARE_LR defaults to 1e-3, the value in the authors' quickstart notebook.

usage: python ref_central.py {erm,spare} SEED EPOCHS DATA_ROOT OUT_JSON [THREADS] [SPARE_LR]
"""
import json, sys, time
import matplotlib, matplotlib.cm
if not hasattr(matplotlib.cm, "get_cmap"):          # spuco 2.0.3 vs matplotlib >= 3.9
    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap
import torch
from torch.optim import SGD
from spuco.datasets import SpuCoMNIST, SpuriousFeatureDifficulty
from spuco.evaluate import Evaluator
from spuco.group_inference import SpareInference
from spuco.models import model_factory
from spuco.robust_train import ERM, SpareTrain
from spuco.utils import Trainer, set_seed

method, seed, epochs, root, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
torch.set_num_threads(int(sys.argv[6]) if len(sys.argv) > 6 else 1)
spare_lr = float(sys.argv[7]) if len(sys.argv) > 7 else 1e-3
dev = torch.device("cpu")
classes = [[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]]
kw = dict(root=root, spurious_feature_difficulty=SpuriousFeatureDifficulty.MAGNITUDE_LARGE, classes=classes,
          download=False)
set_seed(seed)
train = SpuCoMNIST(spurious_correlation_strength=0.995, split="train", **kw); train.initialize()
val = SpuCoMNIST(split="val", **kw); val.initialize()
test = SpuCoMNIST(split="test", **kw); test.initialize()
set_seed(seed)
model = model_factory("lenet", train[0][0].shape, train.num_classes, pretrained=False).to(dev)
class LoggingEvaluator(Evaluator):
    """Prints validation worst-group / balanced accuracy after every epoch (for monitoring)."""
    log = []
    def evaluate(self):
        r = super().evaluate()
        self.log.append((self.worst_group_accuracy[1], sum(self.accuracies.values()) / len(self.accuracies)))
        print(f"epoch {len(self.log) - 1}: val WGA {self.log[-1][0]:.1f} balanced {self.log[-1][1]:.1f}", flush=True)
        return r


val_ev = LoggingEvaluator(testset=val, group_partition=val.group_partition, group_weights=val.group_weights,
                   batch_size=256, model=model, device=dev, verbose=False)
t0 = time.time()
info = {}
if method == "erm":
    algo = ERM(model=model, trainset=train, batch_size=32, num_epochs=epochs, device=dev, val_evaluator=val_ev,
               optimizer=SGD(model.parameters(), lr=1e-3, weight_decay=1e-2, momentum=0.9), verbose=False)
    algo.train()
else:
    tr = Trainer(trainset=train, model=model, batch_size=32, device=dev, verbose=False,
                 optimizer=SGD(model.parameters(), lr=1e-3, weight_decay=1e-2, momentum=0.9))
    tr.train(num_epochs=1)
    probs = torch.nn.functional.softmax(tr.get_trainset_outputs(), dim=1)
    inf = SpareInference(logits=probs, class_labels=train.labels, device=dev, max_clusters=5,
                         high_sampling_power=2, verbose=False)
    part = inf.infer_groups()
    # how well the inferred clusters separate majority from minority examples
    true_min = set(i for (y, s), ids in train.group_partition.items() if y != s for i in ids)
    info["clusters"] = {str(k): {"size": len(v), "minority_frac": sum(i in true_min for i in v) / len(v)}
                        for k, v in sorted(part.items())}
    info["sampling_powers"] = list(inf.sampling_powers)
    algo = SpareTrain(model=model, trainset=train, group_partition=part, sampling_powers=inf.sampling_powers,
                      batch_size=32, num_epochs=epochs, device=dev, val_evaluator=val_ev,
                      optimizer=SGD(model.parameters(), lr=spare_lr, weight_decay=1e-2, momentum=0.9), verbose=False)
    algo.train()
ev = Evaluator(testset=test, group_partition=test.group_partition, group_weights=train.group_weights,
               batch_size=256, model=algo.best_model, device=dev, verbose=False)
ev.evaluate()
acc = {str(k): v for k, v in ev.accuracies.items()}
res = dict(method=method, seed=seed, epochs=epochs, spare_lr=spare_lr if method == 'spare' else None, best_epoch=getattr(algo, "_best_epoch", None),
           best_val_wga=algo._best_wg_acc, test_wga=ev.worst_group_accuracy[1], test_avg_trainweighted=ev.average_accuracy,
           test_balanced_mean=sum(ev.accuracies.values()) / len(ev.accuracies),
           test_minority_mean=sum(v for (y, s), v in ev.accuracies.items() if y != s) / 20,
           minutes=(time.time() - t0) / 60, val_log=val_ev.log, group_acc=acc, **info)
json.dump(res, open(out, "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("group_acc", "clusters")}))
