# spuco_fl: federated / asynchronous training on real SpuCoMNIST

A PyTorch port of the numpy pilot. It uses the `spuco` library's SpuCoMNIST and LeNet and runs on a laptop CPU:
one LeNet epoch over the 48k training images takes about 15 s on one core.

## Setup
```
pip install torch torchvision spuco
```
- Place the MNIST raw files in `<root>/MNIST/raw/`. If torchvision's download is blocked, a mirror is at
  `https://raw.githubusercontent.com/fgnt/mnist/master/` (the four `*-ubyte.gz` files; gunzip them).
- `fl_spuco.py` patches the matplotlib incompatibility in spuco 2.0.3 (`cm.get_cmap`, removed in matplotlib 3.9).
- `load_data()` caches the tensors to `<root>/cache/` on first use (~20 s).

## Files
| File | What it does |
|---|---|
| `fl_spuco.py` | The library: data, LeNet, SGD (plain, weighted-sampling, or delayed/Hogwild-proxy), evaluation, SPARE, federated SPARE, partitions, centralized ERM/SPARE, FedAvg, async FL (FedAsync / ACE / rate-corrected) |
| `run_port_central.py` | Centralized ERM and SPARE, 3 seeds, SpuCo protocol → `results/port_central.json` |
| `ref_central.py`, `run_ref.sh` | The same runs using only the spuco library's own `ERM`, `SpareInference`, `SpareTrain` and `Evaluator`, as a cross-check |
| `smoke_fl.py` | Short end-to-end test of partitions, FedAvg (no SPARE / client SPARE / federated SPARE), federated SPARE cluster purity, async FL and delayed SGD |
| `results/` | Logs and JSON outputs |

## Protocol (centralized, from the SpuCo paper, arXiv 2306.11957v1 App. C.3)

**Data:** SpuCoMNIST, MAGNITUDE_LARGE, correlation 0.995, classes {0,1},{2,3},{4,5},{6,7},{8,9}.

**Training:**
- LeNet, SGD with momentum 0.9, batch size 32, weight decay 1e-2.
- Early stopping on the worst-group accuracy of the balanced validation split.

**Learning rates:**
- ERM: lr 1e-3, as in the paper.
- SPARE: lr 1e-3.
  - The paper's lr 1e-2 collapses to predicting a single class (balanced accuracy 20%) in both the library and this port.
  - 1e-3 is the value in the authors' quickstart notebook.
- SPARE inference: 1 epoch at lr 1e-3, k-means with k = 2..5 chosen by silhouette, sampling power 1 if silhouette ≥ 0.9, else 2.

**Federated SPARE:**
- Clusters are formed per class across all clients by federated Lloyd iterations: the server only sees per-centroid sums and counts.
- k is chosen by the simplified silhouette, which is also aggregatable.
- Each client weights its examples with the global cluster sizes.
- Under FedAvg, a client's aggregation weight is its share of the reweighted objective.

## Example
```python
import fl_spuco as F
d = F.load_data("data", "large", 0.995)
parts = F.partition(d["train"], 10, "concentrated")          # minority groups on clients 0 and 1
r = F.fedavg(d, parts, rounds=100, spare="federated")
r = F.async_fl(d, parts, horizon=100, slow=(0, 1), agg="fedasync")   # minority clients 5x slower
print(r["final"], r["eff_spurious_corr"])
```
