"""Builds ../spuco_fl_experiments.ipynb (markdown + code cells). Run from this folder: python build_notebook.py"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

# ===================================================================================================== title
md(r"""
# Client-Fair Is Not Group-Robust: spurious correlations under federated and asynchronous training

**CS 260D final project — complete code.** Every experiment in our one-page summary is reproduced here:

| § | Content |
|---|---|
| 0 | Configuration (quick check vs full run) |
| 1 | Setup |
| 2 | Data: SpuCoMNIST, notation, a look at the 25 groups |
| 3 | Model and flat parameter vectors |
| 4 | Training step: SGD, weighted sampling, delayed (Hogwild-style) gradients |
| 5 | Metrics: worst-group accuracy and friends |
| 6 | SPARE: inferring groups without labels |
| 7 | Centralized protocol — **Experiment A**: reproduce SpuCo at 99.5% correlation |
| 8 | Federated setting: how data is split over clients |
| 9 | Federated SPARE |
| 10 | FedAvg |
| 11 | Asynchronous FL, rate correction, group-weighted cache, effective correlation $\rho_{\text{eff}}$ |
| 12 | **Experiment B** (optional): FedAvg learning-rate check |
| 13 | **Experiment C**: the federated grid at 95% correlation |
| 14 | Results, figures, comparison with our numbers |

**Before running:** `python spuco_data.py --root data` downloads MNIST and builds the datasets (see `README.md`).
Every experiment writes one JSON file per run into `RESULTS/` and skips runs that already have one, so you can stop
and restart at any point.

**Notation used throughout.** $x$ image, $y\in\{0,\dots,4\}$ class, $s\in\{0,\dots,4\}$ background colour (the
spurious attribute), $g=(y,s)$ group, $\theta$ model parameters, $f_\theta(x)\in\mathbb{R}^5$ logits,
$\ell$ cross-entropy, $\eta$ learning rate, $k$ client index, $D_k$ client $k$'s data, $n_k=|D_k|$.
""")

# ===================================================================================================== 0 config
md(r"""
## 0. Configuration

`MODE = "quick"` runs every code path with tiny budgets (about 15 minutes on 2 CPU cores). The numbers it prints
are **not** meaningful; it only checks that everything runs. `MODE = "full"` uses the settings behind our reported
numbers. On CPU that takes several hours (see `README.md`); use `WORKER` / `N_WORKERS` to split the federated grid over
several copies of this notebook or several machines.
""")
code(r"""
ROOT = "data"              # folder prepared by spuco_data.py
COLOURS = "ours"           # "ours": the exact dataset draw of our experiments; "seeded": a fresh, seeded spuco draw
MODE = "quick"             # "quick" (smoke test) or "full" (reported settings)
THREADS = 2                # torch CPU threads; our runs used 1 thread per process
CENTRAL_SEEDS = [0, 1, 2]  # Experiment A seeds (we used 0, 1, 2)
FL_SEEDS = [0, 1]          # Experiment C seeds (the summary used 0 and 1)
WORKER, N_WORKERS = 0, 1   # run only every N_WORKERS-th job of Experiment C, starting at WORKER

RUN_A = True               # Experiment A: centralized ERM / SPARE at 99.5% (our implementation)
RUN_A_LIBRARY = False      # Experiment A': the same with the spuco library's own classes (slow; cross-check)
RUN_B = False              # Experiment B: FedAvg learning-rate check (how lr 0.05 was chosen)
RUN_C = True               # Experiment C: the federated grid at 95%

QUICK = MODE == "quick"
if QUICK:                  # tiny budgets: only checks that the code runs
    CENTRAL_SEEDS, FL_SEEDS = CENTRAL_SEEDS[:1], FL_SEEDS[:1]
    A_EPOCHS = dict(erm=2, spare=2); C_CENTRAL_EPOCHS = dict(erm=2, spare=2)
    ROUNDS, HORIZON, EVERY, SWEEP_ROUNDS = 4, 6, 2, 4
else:                      # reported settings
    A_EPOCHS = dict(erm=30, spare=50); C_CENTRAL_EPOCHS = dict(erm=30, spare=50)
    ROUNDS, HORIZON, EVERY, SWEEP_ROUNDS = 100, 100, 5, 30
RESULTS = "results_quick" if QUICK else "results"
print(f"MODE={MODE}  results -> {RESULTS}/")
""")

# ===================================================================================================== 1 setup
md(r"""
## 1. Setup

spuco 2.0.3 calls `matplotlib.cm.get_cmap`, which matplotlib 3.9 removed; the first lines restore it before spuco is
imported (the same patch is inside `spuco_data.py`).
""")
code(r"""
import copy, json, math, os, time
from collections import deque

import matplotlib, matplotlib.cm
if not hasattr(matplotlib.cm, "get_cmap"):
    matplotlib.cm.get_cmap = matplotlib.colormaps.get_cmap
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils import parameters_to_vector, vector_to_parameters
import sklearn, spuco
from importlib.metadata import version

import spuco_data as D     # the separate data file

torch.set_num_threads(THREADS)
os.makedirs(RESULTS, exist_ok=True)
K = 5                      # number of classes = number of colours
print("torch", torch.__version__, "| spuco", version("spuco"), "| scikit-learn", sklearn.__version__,
      "| numpy", np.__version__, "| threads", torch.get_num_threads())
""")

# ===================================================================================================== 2 data
md(r"""
## 2. Data: SpuCoMNIST

SpuCoMNIST (Joshi et al., SpuCo benchmark) turns MNIST into a spurious-correlation problem:

* **Classes.** $y\in\{0,\dots,4\}$; class $y$ is the digit pair $\{2y, 2y+1\}$.
* **Spurious attribute.** $s\in\{0,\dots,4\}$ is a background colour (5 hues of the HSV colour map) painted on the
  zero pixels of the digit: $\;x_{\text{rgb}} = \text{bg}(\text{colour}_s)\odot\mathbb{1}[x_{\text{gray}}=0] + x_{\text{gray}}$
  (LARGE magnitude = the whole background).
* **Groups.** $g=(y,s)$, 25 of them. *Majority* groups have $s=y$; *minority* groups have $s\neq y$ (20 groups).
* **Spurious correlation strength** $\rho$: in the training split, a fraction $\rho$ of every class gets $s=y$ and the
  rest is spread evenly over the other 4 colours, so
  $$\Pr_{\text{train}}(s=y)=\rho,\qquad n^{\text{train}}_{(y,s)}\approx\tfrac{1-\rho}{4}\,n_y\ \text{ for } s\neq y .$$
  Validation and test colours are uniform, so all 25 groups are about equally frequent there.
* **Splits** (fixed by spuco): 48,004 train / 11,996 validation / 10,000 test.

A model that predicts from colour alone gets $\rho$ training accuracy, 100% on majority groups and 0% on minority groups,
which is exactly what ERM learns at $\rho=0.995$.

We use $\rho=0.995$ (the SpuCo paper's setting, Experiment A) and $\rho=0.95$ (the federated experiments: at 0.995
there are only about 10 training images per minority group, too few for federated training to make progress within our
compute budget).
""")
code(r"""
D.download_mnist(ROOT)                                                  # no-op if the files are already there
data995 = D.load_data(ROOT, "large", 0.995, colours=COLOURS)
data95 = D.load_data(ROOT, "large", 0.95, colours=COLOURS)
for name, d in (("rho = 0.995", data995), ("rho = 0.95", data95)):
    print(name); D.describe(d)
""")
code(r"""
def group_ids(y, s):
    # group index g = K*y + s, in 0..24
    return y * K + s

# training-set group counts n_(y,s) at rho = 0.95: rows = class y, columns = colour s
y_tr, s_tr = data95["train"][1], data95["train"][2]
counts = torch.bincount(group_ids(y_tr, s_tr), minlength=K * K).reshape(K, K)
print("n_(y,s), rho=0.95 (diagonal = majority groups):\n", counts.numpy())

# one test image per group
X_te, y_te, s_te = data995["test"]
fig, ax = plt.subplots(K, K, figsize=(6, 6))
for y in range(K):
    for s in range(K):
        i = int(torch.nonzero((y_te == y) & (s_te == s))[0])
        ax[y, s].imshow(X_te[i].permute(1, 2, 0).numpy()); ax[y, s].set_xticks([]); ax[y, s].set_yticks([])
        if s == 0: ax[y, s].set_ylabel(f"y={y}\n({2*y},{2*y+1})", fontsize=8)
        if y == 0: ax[y, s].set_title(f"s={s}", fontsize=8)
fig.suptitle("SpuCoMNIST groups (y, s); the diagonal holds the majority groups", fontsize=9)
plt.tight_layout(); plt.show()
""")

# ===================================================================================================== 3 model
md(r"""
## 3. Model and flat parameter vectors

All runs use spuco's LeNet (2 conv + 3 fully connected layers, $d = 61{,}581$ parameters), the architecture of the
SpuCo paper. Federated algorithms average models, so we handle parameters as one flat vector $\theta\in\mathbb{R}^d$.

**Two pitfalls we hit (both fixed here).**

1. `torch.nn.utils.vector_to_parameters(v, params)` makes the parameters *views* of `v`. Training then writes into `v`
   in place, e.g. into the FedAvg global model while one client trains, so clients silently train one after another
   instead of in parallel. `set_vec` therefore copies `v` first.
2. spuco's `model_factory` reseeds torch from spuco's own seed, which is **random unless `spuco.utils.set_seed` is
   called**, so `torch.manual_seed` alone does not fix the initial weights. In our reported runs the initialization
   was therefore unseeded: each seed is still an independent run, but those exact numbers cannot be re-created.
   `new_model` now calls `set_seed(seed)`, so every run in this notebook is deterministic.

The cell checks both.
""")
code(r"""
def new_model(seed):
    from spuco.models import model_factory
    from spuco.utils import set_seed
    set_seed(seed)                     # spuco reseeds torch inside model_factory with its own (otherwise random) seed
    torch.manual_seed(seed)
    return model_factory("lenet", (3, 28, 28), K, pretrained=False)

def get_vec(model):
    # theta as one flat vector (a copy)
    return parameters_to_vector(model.parameters()).detach().clone()

def set_vec(model, v):
    # copy v into the model (copy first: vector_to_parameters would make the parameters views of v)
    vector_to_parameters(v.detach().clone(), model.parameters())

m = new_model(0); theta = get_vec(m); before = theta.clone(); set_vec(m, theta)
torch.optim.SGD(m.parameters(), lr=0.1).zero_grad()
F.cross_entropy(m(torch.randn(8, 3, 28, 28)), torch.randint(0, K, (8,))).backward()
torch.optim.SGD(m.parameters(), lr=0.1).step()
print("d =", theta.numel(), "| global vector untouched by a training step:", torch.equal(theta, before),
      "| same seed gives the same initial model:", torch.equal(get_vec(new_model(0)), get_vec(new_model(0))))
""")

# ===================================================================================================== 4 training
md(r"""
## 4. Training step

**SGD with weight decay and momentum** (PyTorch convention), on a mini-batch $B$ of size $b=32$:
$$g_t=\frac1{|B|}\sum_{i\in B}\nabla_\theta\,\ell\big(f_{\theta_t}(x_i),y_i\big)+\lambda\,\theta_t,\qquad
v_t=\mu\,v_{t-1}+g_t,\qquad \theta_{t+1}=\theta_t-\eta\,v_t ,$$
with weight decay $\lambda$ and momentum $\mu$ ($\mu=0$: plain SGD).

**Which examples form the batches.** Without weights: each epoch is a random permutation of the data. With
per-example sampling weights $w_i$ (used by SPARE): each epoch draws $n$ indices i.i.d. with
$\Pr(i)=w_i/\sum_j w_j$, with replacement, as spuco's `SpareTrain` does.

**Delayed gradients (Hogwild proxy, for later experiments).** With `delay = D`, the gradient at step $t$ is taken at a
random stale iterate, $\theta_{t+1}=\theta_t-\eta\,\nabla\ell(\theta_{t-d_t})$ with $d_t\sim\mathcal U\{0,\dots,D\}$.
""")
code(r"""
def sgd_train(model, X, y, *, lr, wd=0.0, momentum=0.0, bs=32, epochs=1, weights=None, gen=None, opt=None, delay=0):
    # Trains `model` in place. weights: sampling weights (n draws with replacement per epoch); None: shuffle.
    # opt: pass an optimizer to keep momentum across calls (centralized training); else a fresh SGD (an FL client).
    n = len(y)
    opt = opt or torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=momentum)
    shadow = copy.deepcopy(model) if delay > 0 else None
    past = deque(maxlen=delay + 1)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(n, generator=gen) if weights is None else \
            torch.multinomial(weights, n, replacement=True, generator=gen)
        for b in range(0, n, bs):
            idx = order[b:b + bs]
            if delay > 0:                                  # gradient at a stale iterate theta_{t - d_t}
                past.append(get_vec(model))
                d = int(torch.randint(0, len(past), (1,), generator=gen))
                set_vec(shadow, past[-1 - d]); shadow.zero_grad()
                F.cross_entropy(shadow(X[idx]), y[idx]).backward()
                for p, q in zip(model.parameters(), shadow.parameters()):
                    p.grad = q.grad.clone()
            else:
                opt.zero_grad()
                F.cross_entropy(model(X[idx]), y[idx]).backward()
            opt.step()
    return model

@torch.no_grad()
def predict(model, X, bs=2000, probs=False):
    # argmax predictions, or softmax probabilities p = softmax(f_theta(x)) when probs=True
    model.eval()
    out = torch.cat([model(X[i:i + bs]) for i in range(0, len(X), bs)])
    return out.softmax(1) if probs else out.argmax(1)
""")

# ===================================================================================================== 5 metrics
md(r"""
## 5. Metrics

For a split with group sets $T_g$ (examples of group $g$):
$$\text{acc}_g=\frac{1}{|T_g|}\sum_{i\in T_g}\mathbb{1}[\hat y_i=y_i],\qquad
\textbf{WGA}=\min_g \text{acc}_g ,$$
$$\text{minority acc.}=\frac1{20}\sum_{g:\,s\neq y}\text{acc}_g,\qquad
\text{majority acc.}=\frac15\sum_{g:\,s=y}\text{acc}_g,\qquad
\text{balanced}=\frac1{25}\sum_g \text{acc}_g ,$$
$$\text{avg (train-weighted)}=\sum_g \pi_g\,\text{acc}_g,\qquad \pi_g=\frac{n^{\text{train}}_g}{n^{\text{train}}} .$$

The last one is what the SpuCo paper and spuco's `Evaluator` call "average accuracy": accuracy you would get on test
data distributed like the training data. All metrics are computed on the balanced **test** split; model selection
uses **WGA on the validation split** (which has group labels; this assumption is standard in the group-robustness
literature).
""")
code(r"""
@torch.no_grad()
def evaluate(model, split, train_split=None):
    X, y, s = split
    pred = predict(model, X)
    g = group_ids(y, s)
    acc = {gi: (pred[g == gi] == y[g == gi]).float().mean().item() for gi in range(K * K) if (g == gi).any()}
    res = dict(wga=min(acc.values()), balanced=float(np.mean(list(acc.values()))),
               minority=float(np.mean([a for gi, a in acc.items() if gi // K != gi % K])),
               majority=float(np.mean([a for gi, a in acc.items() if gi // K == gi % K])))
    if train_split is not None:                            # pi_g = training group frequencies
        pi = torch.bincount(group_ids(train_split[1], train_split[2]), minlength=K * K).float() / len(train_split[1])
        res["avg_trainweighted"] = float(sum(pi[gi] * a for gi, a in acc.items()))
    return res
""")

# ===================================================================================================== 6 SPARE
md(r"""
## 6. SPARE: inferring groups without labels

SPARE (Yang, Gan, Dziugaite & Mirzasoleiman, AISTATS 2024) uses the fact that networks learn the *simpler* spurious
feature first. After a short training phase (1 epoch), outputs already separate by colour, so clustering them
recovers the groups.

1. **Early outputs.** $z_i=\text{softmax}(f_{\theta_{\text{early}}}(x_i))\in\Delta^{4}$.
2. **Cluster per class.** For each class $c$, run k-means on $\{z_i: y_i=c\}$,
   $$\min_{\mu_1,\dots,\mu_k}\sum_{i:\,y_i=c}\ \min_j\lVert z_i-\mu_j\rVert^2 ,$$
   for $k=2,\dots,5$, and keep the $k$ with the best mean silhouette
   $$\text{sil}(i)=\frac{b(i)-a(i)}{\max\{a(i),b(i)\}},$$
   where $a(i)$ is $i$'s mean distance to its own cluster and $b(i)$ its mean distance to the nearest other cluster.
3. **Sampling weights.** With $C(i)$ the cluster of $i$ and power $p_c=1$ if class $c$'s silhouette $\ge0.9$
   (well-separated clusters) else $p_c=2$:
   $$w_i=\frac{|C(i)|^{-p_c}}{\sum_{j:\,y_j=c}|C(j)|^{-p_c}}\qquad(\text{every class gets total weight }1).$$
   With $p_c=1$ every cluster of a class gets the same total sampling mass: group-balanced sampling, since a tiny
   minority cluster is drawn as often as the huge majority cluster.
4. **Retrain** with the weighted sampling of §4.

`cluster_purity` reports, for each inferred cluster, its size and the fraction of true minority-group examples
(1.0 or 0.0 means a perfect split).
""")
code(r"""
def _kmeans(Z, k, seed):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Z)
    return km.labels_, km.cluster_centers_

def _weights_from_clusters(y, labels, sizes, powers):
    # w_i = |C(i)|^(-p_c), normalised so every class has total weight 1
    w = np.array([1.0 / sizes[(int(c), int(l))] ** powers[int(c)] for c, l in zip(y, labels)])
    for c in range(K):
        if (y == c).any():
            w[y == c] /= w[y == c].sum()
    return w

def spare_weights(probs, y, max_clusters=5, sil_threshold=0.9, high_power=2, seed=0):
    from sklearn.metrics import silhouette_score
    probs, y = np.asarray(probs), np.asarray(y)
    labels = np.zeros(len(y), int); sizes, powers, sils = {}, {}, {}
    for c in range(K):
        ids = np.where(y == c)[0]
        if len(ids) < 2:
            powers[c] = 1; sizes[(c, 0)] = len(ids); continue
        Z, best = probs[ids], None
        for k in range(2, min(max_clusters, len(ids) - 1) + 1):      # pick k by silhouette
            lab, _ = _kmeans(Z, k, seed)
            if len(set(lab)) < 2:
                continue
            sc = silhouette_score(Z, lab)
            if best is None or sc > best[0]:
                best = (sc, lab)
        if best is None:
            best = (1.0, np.zeros(len(ids), int))
        sils[c], lab = best
        labels[ids] = lab
        for l in set(lab):
            sizes[(c, int(l))] = int((lab == l).sum())
        powers[c] = 1 if sils[c] >= sil_threshold else high_power
    return _weights_from_clusters(y, labels, sizes, powers), dict(labels=labels, sizes=sizes, powers=powers, sil=sils)

def cluster_purity(labels, y, s):
    # {(class, cluster): (size, fraction of minority-group examples)}
    return {(c, int(l)): (int(((y == c) & (labels == l)).sum()), float((s[(y == c) & (labels == l)] != c).mean()))
            for c in range(K) for l in np.unique(labels[y == c])}
""")

# ===================================================================================================== 7 central
md(r"""
## 7. Centralized protocol and Experiment A

**Protocol** (SpuCo paper, App. C.3): LeNet, SGD with momentum $\mu=0.9$, batch 32, weight decay $\lambda=10^{-2}$, and
**early stopping on validation WGA**:
$$e^\star=\arg\max_{e}\ \text{WGA}_{\text{val}}(\theta_e)\quad(\text{first maximum}),\qquad\text{report test metrics of }\theta_{e^\star}.$$

* ERM: $\eta=10^{-3}$, 30 epochs (validation WGA is 0 at every epoch; the paper uses 50).
* SPARE: 1 inference epoch at $\eta=10^{-3}$, then 50 epochs at $\eta=10^{-3}$. **The paper's $\eta=10^{-2}$ makes training
  collapse** to predicting a single class (balanced accuracy 20%, in both spuco's own implementation and ours); $10^{-3}$
  is the value in the authors' quickstart notebook. The best epoch comes after epoch 30, hence 50 epochs.
""")
code(r"""
def central(data, method="erm", epochs=50, lr=1e-3, wd=1e-2, momentum=0.9, bs=32, seed=0,
            infer_epochs=1, infer_lr=1e-3, infer_wd=1e-2, spare_kw=None, log=print):
    tr, va, te = data["train"], data["val"], data["test"]
    X, y, s = tr
    gen = torch.Generator().manual_seed(seed)
    model = new_model(seed)
    weights, info = None, {}
    if method == "spare":                                  # 1) early model, 2) clusters, 3) weights
        opt = torch.optim.SGD(model.parameters(), lr=infer_lr, weight_decay=infer_wd, momentum=momentum)
        sgd_train(model, X, y, lr=infer_lr, bs=bs, epochs=infer_epochs, gen=gen, opt=opt)
        w, inf = spare_weights(predict(model, X, probs=True).numpy(), y.numpy(), seed=seed, **(spare_kw or {}))
        weights = torch.tensor(w, dtype=torch.float)
        info = dict(powers=inf["powers"], sil={c: float(v) for c, v in inf["sil"].items()},
                    purity={str(k): v for k, v in cluster_purity(inf["labels"], y.numpy(), s.numpy()).items()})
    opt = torch.optim.SGD(model.parameters(), lr=lr, weight_decay=wd, momentum=momentum)
    best, hist = None, []
    for e in range(epochs):
        sgd_train(model, X, y, lr=lr, bs=bs, epochs=1, weights=weights, gen=gen, opt=opt)
        v = evaluate(model, va)
        hist.append((e, v["wga"], v["balanced"]))
        if best is None or v["wga"] > best[0]:              # early stopping on validation WGA
            best = (v["wga"], e, get_vec(model))
        log(f"{method} seed {seed} epoch {e}: val WGA {v['wga']:.3f} balanced {v['balanced']:.3f}")
    set_vec(model, best[2])
    res = evaluate(model, te, tr)
    res.update(best_epoch=best[1], best_val_wga=best[0], val_hist=hist, **info)
    return res

def run_once(path, fn):
    # run fn() unless path exists; store the result as JSON (makes every experiment resumable)
    if os.path.exists(path):
        return json.load(open(path))
    t = time.time(); r = fn(); r["minutes"] = (time.time() - t) / 60
    json.dump(r, open(path, "w"), default=float)
    return r

fmt = lambda v: f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}"
""")
md(r"""
### Experiment A: reproduce SpuCo's centralized numbers ($\rho=0.995$)

| | Paper WGA | Paper avg | **Ours WGA** (3 seeds) | **Ours avg** |
|---|---|---|---|---|
| ERM | 0.0 ± 0.0 | 99.5 ± 0.0 | 0.0 ± 0.0 | 99.5 ± 0.0 |
| SPARE | 78.6 ± 4.6 | 97.2 ± 0.6 | 70.4 ± 2.6 | 98.0 ± 0.6 |

Ours is within about 2 standard deviations of the paper. After one inference epoch, SPARE's clusters match the true
groups almost exactly (purity 1.0 / 0.0).
""")
code(r"""
if RUN_A:
    os.makedirs(f"{RESULTS}/central995", exist_ok=True)
    A = {}
    for method in ("erm", "spare"):
        for seed in CENTRAL_SEEDS:
            r = run_once(f"{RESULTS}/central995/{method}_s{seed}.json",
                         lambda: central(data995, method, epochs=A_EPOCHS[method], seed=seed, log=lambda m: None))
            A.setdefault(method, []).append(r)
            print(f"{method} seed {seed}: test WGA {100*r['wga']:.1f}  avg {100*r['avg_trainweighted']:.1f}  "
                  f"minority {100*r['minority']:.1f}  best epoch {r['best_epoch']}  ({r['minutes']:.1f} min)")
    for method, rs in A.items():
        print(f"{method.upper():5s} WGA {fmt([100*r['wga'] for r in rs])}  avg {fmt([100*r['avg_trainweighted'] for r in rs])}")
    if "spare" in A:
        pur = A["spare"][0]["purity"]
        print("SPARE clusters of seed", CENTRAL_SEEDS[0], "(class, cluster): (size, minority fraction):",
              {k: (v[0], round(v[1], 2)) for k, v in pur.items()})
""")
md(r"""
### Experiment A′ (optional): the same with the spuco library's own classes

A cross-check that uses only spuco's `ERM`, `SpareInference`, `SpareTrain` and `Evaluator`, so none of our training
code is involved. Our runs gave SPARE 73.6 / 66.6 / 58.9 (30 epochs) and ERM 0.0 (99.5 average). The library is slow
(its `SpareTrain` set-up is quadratic in the data size): about 15 min per SPARE run on 1 core.
""")
code(r"""
def library_run(method, seed, epochs, strength=0.995, spare_lr=1e-3):
    from spuco.datasets import SpuCoMNIST
    from spuco.evaluate import Evaluator
    from spuco.group_inference import SpareInference
    from spuco.models import model_factory
    from spuco.robust_train import ERM, SpareTrain
    from spuco.utils import Trainer, set_seed
    dev = torch.device("cpu")
    kw = dict(root=ROOT, spurious_feature_difficulty=D._difficulty("large"), classes=D.CLASSES, download=False)
    set_seed(seed)       # note: this also fixes spuco's colour draw (a seeded draw, not our exact one)
    train = SpuCoMNIST(spurious_correlation_strength=strength, split="train", **kw); train.initialize()
    val = SpuCoMNIST(split="val", **kw); val.initialize()
    test = SpuCoMNIST(split="test", **kw); test.initialize()
    set_seed(seed)
    model = model_factory("lenet", train[0][0].shape, train.num_classes, pretrained=False).to(dev)
    val_ev = Evaluator(testset=val, group_partition=val.group_partition, group_weights=val.group_weights,
                       batch_size=256, model=model, device=dev, verbose=False)
    if method == "erm":
        algo = ERM(model=model, trainset=train, batch_size=32, num_epochs=epochs, device=dev, val_evaluator=val_ev,
                   optimizer=torch.optim.SGD(model.parameters(), lr=1e-3, weight_decay=1e-2, momentum=0.9))
    else:
        tr = Trainer(trainset=train, model=model, batch_size=32, device=dev,
                     optimizer=torch.optim.SGD(model.parameters(), lr=1e-3, weight_decay=1e-2, momentum=0.9))
        tr.train(num_epochs=1)
        inf = SpareInference(logits=torch.softmax(tr.get_trainset_outputs(), 1), class_labels=train.labels,
                             device=dev, max_clusters=5, high_sampling_power=2)
        part = inf.infer_groups()
        algo = SpareTrain(model=model, trainset=train, group_partition=part, sampling_powers=inf.sampling_powers,
                          batch_size=32, num_epochs=epochs, device=dev, val_evaluator=val_ev,
                          optimizer=torch.optim.SGD(model.parameters(), lr=spare_lr, weight_decay=1e-2, momentum=0.9))
    algo.train()
    ev = Evaluator(testset=test, group_partition=test.group_partition, group_weights=train.group_weights,
                   batch_size=256, model=algo.best_model, device=dev, verbose=False)
    ev.evaluate()
    return dict(wga=ev.worst_group_accuracy[1] / 100, avg_trainweighted=ev.average_accuracy / 100)

if RUN_A_LIBRARY:
    os.makedirs(f"{RESULTS}/library995", exist_ok=True)
    for method, ep in (("erm", 2 if QUICK else 20), ("spare", 2 if QUICK else 30)):
        for seed in CENTRAL_SEEDS:
            r = run_once(f"{RESULTS}/library995/{method}_s{seed}.json", lambda: library_run(method, seed, ep))
            print(f"library {method} seed {seed}: WGA {100*r['wga']:.1f}  avg {100*r['avg_trainweighted']:.1f}")
""")

# ===================================================================================================== 8 partitions
md(r"""
## 8. Federated setting: splitting data over clients

$N=10$ clients. Client $k$ holds $D_k$ with $n_k=|D_k|$ examples, $m_k$ of them in minority groups.

* **iid**: a random equal split.
* **concentrated** (used in all reported runs): majority-group examples split evenly over all clients, and **every
  minority-group example on clients 0 and 1**. This models minority data that lives on a few devices.
* **dirichlet($\alpha$)** (for later experiments): every group $g$ is split with proportions
  $q_g\sim\text{Dir}(\alpha\mathbf 1_N)$; small $\alpha$ concentrates each group on a few clients.
""")
code(r"""
def partition(train, n_clients, mode, seed=0, n_minority_clients=2, alpha=1.0):
    _, y, s = train
    y, s = y.numpy(), s.numpy()
    rng = np.random.default_rng(seed)
    if mode == "iid":
        idx = rng.permutation(len(y))
        return [np.sort(idx[k::n_clients]) for k in range(n_clients)]
    if mode == "concentrated":
        mino = rng.permutation(np.where(s != y)[0]); maj = rng.permutation(np.where(s == y)[0])
        parts = [list(maj[k::n_clients]) for k in range(n_clients)]
        for j, i in enumerate(mino):                       # all minority examples on the first clients
            parts[j % n_minority_clients].append(i)
        return [np.sort(np.array(p)) for p in parts]
    if mode == "dirichlet":
        parts = [[] for _ in range(n_clients)]
        g = y * K + s
        for gi in np.unique(g):
            ids = rng.permutation(np.where(g == gi)[0])
            cuts = (np.cumsum(rng.dirichlet(alpha * np.ones(n_clients)))[:-1] * len(ids)).astype(int)
            for k, chunk in enumerate(np.split(ids, cuts)):
                parts[k].extend(chunk)
        return [np.sort(np.array(p, dtype=int)) for p in parts]
    raise ValueError(mode)

def minority_counts(train, parts):
    # (m_k, n_k) for every client
    _, y, s = train
    return np.array([int((y[p] != s[p]).sum()) for p in parts]), np.array([len(p) for p in parts])

for mode in ("iid", "concentrated"):
    m_k, n_k = minority_counts(data95["train"], partition(data95["train"], 10, mode, seed=0))
    print(f"{mode:12s} n_k = {n_k.tolist()}\n{'':12s} m_k = {m_k.tolist()}")
""")

# ===================================================================================================== 9 fed SPARE
md(r"""
## 9. Federated SPARE

Run locally on each client, SPARE breaks under the concentrated split: a client with no minority data still finds
"clusters" (and upsamples noise), while the two minority clients over-weight their own groups. Federated SPARE builds the
clusters **across all clients**, and the server only ever sees sums and counts that secure aggregation can hide.

For class $c$, clients hold $Z_k^c=\{z_i: i\in D_k, y_i=c\}$ (outputs of the current global model).

1. **Federated Lloyd iterations.** The server broadcasts centroids $\mu_1,\dots,\mu_k$. Each client assigns its points,
   $a(i)=\arg\min_j\lVert z_i-\mu_j\rVert$, and returns per-centroid sums and counts
   $$S_{k,j}=\sum_{i\in Z_k^c:\,a(i)=j} z_i,\qquad N_{k,j}=\big|\{i\in Z_k^c: a(i)=j\}\big| ;$$
   the server updates $\mu_j\leftarrow \sum_k S_{k,j}\,/\sum_k N_{k,j}$. That is exactly a centralized Lloyd step.
   (Initial centroids: k-means++ on a small random sample, a simulation shortcut.)
2. **Choosing $k$.** The usual silhouette needs all pairwise distances, so we use the *simplified* silhouette
   $\tilde a(i)=\lVert z_i-\mu_{a(i)}\rVert$, $\tilde b(i)=\min_{j\neq a(i)}\lVert z_i-\mu_j\rVert$,
   $\widetilde{\text{sil}}(i)=(\tilde b-\tilde a)/\max\{\tilde a,\tilde b\}$, whose per-client sums are aggregatable.
3. **Weights from global counts.** With $N_{c,j}=\sum_k N_{k,j}$ and the power $p_c$ of §6,
   $$w_i=\frac{N_{c,C(i)}^{-p_c}}{M_c},\qquad M_c=\sum_j N_{c,j}\cdot N_{c,j}^{-p_c},$$
   so every class again has total weight 1, computed from counts only.
4. **Client mass** (its share of the reweighted objective), used for aggregation: $A_k=\sum_{i\in D_k} w_i$.

*Privacy note:* the counts $N_{k,j}$ reveal how many examples of each inferred group a client holds, hence the need for
secure aggregation (and possibly DP noise), which is part of our plan.
""")
code(r"""
def fed_spare_weights(probs_list, y_list, max_clusters=5, sil_threshold=0.9, high_power=2, iters=30, seed=0):
    rng = np.random.default_rng(seed)
    P = [np.asarray(p) for p in probs_list]; Y = [np.asarray(v) for v in y_list]
    cent_by_class, powers, sizes, sils = {}, {}, {}, {}
    for c in range(K):
        Zs = [p[v == c] for p, v in zip(P, Y)]             # Z_k^c, one array per client
        n_c = sum(len(z) for z in Zs)
        if n_c < 2:
            cent_by_class[c] = np.zeros((1, K)); powers[c] = 1; sizes[(c, 0)] = n_c; continue
        pool = np.concatenate([z[rng.random(len(z)) < min(1.0, 2000 / n_c)] for z in Zs if len(z)])
        best = None
        for k in range(2, max_clusters + 1):
            if len(pool) <= k:
                break
            _, C = _kmeans(pool, k, seed)                   # initial centroids
            for _ in range(iters):                          # federated Lloyd: S_{k,j}, N_{k,j} summed over clients
                S = np.zeros_like(C); N = np.zeros(k)
                for z in Zs:
                    if len(z) == 0:
                        continue
                    a = ((z[:, None, :] - C[None]) ** 2).sum(-1).argmin(1)
                    np.add.at(S, a, z); N += np.bincount(a, minlength=k)
                newC = np.where(N[:, None] > 0, S / np.maximum(N, 1)[:, None], C)
                if np.allclose(newC, C):
                    break
                C = newC
            tot, cnt = 0.0, 0                               # simplified silhouette, summed over clients
            for z in Zs:
                if len(z) == 0:
                    continue
                ds = np.sort(np.sqrt(((z[:, None, :] - C[None]) ** 2).sum(-1)), 1)
                tot += float(np.sum((ds[:, 1] - ds[:, 0]) / np.maximum(np.maximum(ds[:, 0], ds[:, 1]), 1e-12)))
                cnt += len(z)
            sc = tot / cnt
            if best is None or sc > best[0]:
                best = (sc, C, N)
        sils[c], cent_by_class[c], N = best
        for l in range(len(N)):
            sizes[(c, l)] = int(N[l])                       # global counts N_{c,j}
        powers[c] = 1 if sils[c] >= sil_threshold else high_power
    out = []                                                # each client labels its points with the global centroids
    for p, v in zip(P, Y):
        lab = np.zeros(len(v), int)
        for c in range(K):
            if (v == c).any():
                lab[v == c] = ((p[v == c][:, None, :] - cent_by_class[c][None]) ** 2).sum(-1).argmin(1)
        out.append((np.array([1.0 / max(sizes[(int(c), int(l))], 1) ** powers[int(c)] for c, l in zip(v, lab)]), lab))
    cls_mass = {c: sum(sizes[(c, l)] / max(sizes[(c, l)], 1) ** powers[c] for (cc, l) in sizes if cc == c)
                for c in range(K)}                          # M_c, from counts only
    ws = [np.array([wi / cls_mass[int(c)] for wi, c in zip(w, v)]) for (w, _), v in zip(out, Y)]
    return ws, dict(labels=[lab for _, lab in out], sizes=sizes, powers=powers, sil=sils)
""")

# ===================================================================================================== 10 FedAvg
md(r"""
## 10. FedAvg

Each round, every client starts from the global model $\theta^t$, runs one local epoch of plain SGD
($\eta=0.05$, $\lambda=10^{-2}$, batch 32), and the server averages:
$$\theta^{t+1}=\frac{\sum_{k\in S_t} A_k\,\theta_k^{t+1}}{\sum_{k\in S_t} A_k},\qquad
A_k=\begin{cases}n_k & \text{no SPARE or client-local SPARE}\\ \sum_{i\in D_k} w_i & \text{federated SPARE}\end{cases}$$
($S_t$ = all clients in our runs). SPARE weights are computed once, after round 2, from the global model's outputs.

**Checkpoint selection for federated runs.** We evaluate every 5 rounds and report the test metrics at the checkpoint
with the best validation WGA, **breaking ties by the latest checkpoint** (so a run whose validation WGA stays at 0 is
reported at its end rather than at its first evaluation).
""")
code(r"""
def _eval_point(model, data, hist, t):
    ev = evaluate(model, data["test"], data["train"])
    ev["val_wga"] = evaluate(model, data["val"])["wga"]
    hist.append((t, ev))
    return ev

def _summary(hist):
    # final = last checkpoint; selected = best validation WGA, ties broken by the latest checkpoint
    best = max(range(len(hist)), key=lambda i: (hist[i][1]["val_wga"], i))
    return dict(final=hist[-1][1], selected=dict(hist[best][1], at=hist[best][0]))

def fedavg(data, parts, rounds, *, local_epochs=1, lr=0.05, wd=1e-2, momentum=0.0, bs=32, frac=1.0,
           spare=None, spare_round=2, eval_every=5, seed=0, spare_kw=None, log=print):
    tr = data["train"]; X, y, s = tr
    gen = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    model = new_model(seed); w_glob = get_vec(model)
    n_cl = len(parts); sw = [None] * n_cl
    agg = np.array([len(p) for p in parts], float)         # A_k = n_k
    hist, info = [], {}
    for r in range(1, rounds + 1):
        if spare and r == spare_round + 1:                 # SPARE from the global model after `spare_round` rounds
            set_vec(model, w_glob)
            probs = [predict(model, X[p], probs=True).numpy() for p in parts]
            ys = [y[p].numpy() for p in parts]
            if spare == "client":
                ws = [spare_weights(pr, yy, seed=seed, **(spare_kw or {}))[0] for pr, yy in zip(probs, ys)]
            else:
                ws, inf = fed_spare_weights(probs, ys, seed=seed, **(spare_kw or {}))
                agg = np.array([w.sum() for w in ws])      # A_k = sum of the client's weights
                info = dict(powers=inf["powers"], sizes={str(k): v for k, v in inf["sizes"].items()})
            sw = [torch.tensor(w, dtype=torch.float) for w in ws]
        chosen = rng.choice(n_cl, max(1, int(round(frac * n_cl))), replace=False)
        acc, tot = torch.zeros_like(w_glob), 0.0
        for k in chosen:                                   # local training, all from the same theta^t
            set_vec(model, w_glob)
            p = parts[k]
            sgd_train(model, X[p], y[p], lr=lr, wd=wd, momentum=momentum, bs=bs, epochs=local_epochs,
                      weights=sw[k], gen=gen)
            acc += agg[k] * get_vec(model); tot += agg[k]
        w_glob = acc / tot                                 # weighted average
        if r % eval_every == 0 or r == rounds:
            set_vec(model, w_glob)
            ev = _eval_point(model, data, hist, r)
            log(f"fedavg r{r}: WGA {ev['wga']:.3f} minority {ev['minority']:.3f}")
    return dict(hist=hist, **_summary(hist), **info)
""")

# ===================================================================================================== 11 async
md(r"""
## 11. Asynchronous FL

**Clock.** An event-driven simulation: a fast client needs $\tau_k=1$ time unit per local epoch and a slow one
$\tau_k=5$ (each job ±5% jitter). Client $k$ downloads the current model (server version $v_0$), trains one local epoch,
and its model $\theta_k$ arrives at time $t$, when the server is at version $v$. Its **staleness** is $v-v_0$.

**FedAsync mixing** (Xie et al.) with polynomial staleness decay, scaled by the client's mass:
$$\theta\leftarrow(1-a_k)\,\theta+a_k\,\theta_k,\qquad a_k=\min\Big\{0.9,\ \frac{\alpha\,\lambda_k}{\sqrt{1+(v-v_0)}}\Big\},
\qquad \alpha=0.5 ,$$
with $\lambda_k=1$ without SPARE and $\lambda_k=A_k/\bar A$ (federated-SPARE mass over its mean) once SPARE is on
(at time 3, after the first wave of updates).

**Rate correction** (1/rate scaling, the idea behind FedStaleWeight / FedAU): with $u_k$ updates received from client
$k$ by time $t$ and rate $r_k=u_k/t$, multiply $a_k$ by $\bar r/r_k$ before the cap, so a slow client's total
influence matches its data share. Applied to ERM, this is *client-fair*; combined with $\lambda_k$ it is our
**group- and rate-aware** mixing.

**Group-weighted cache** (ACE-style all-client engagement): keep every client's latest model $\theta_k^{\text{last}}$
and set, on each arrival,
$$\theta=\frac{\sum_k n_k\lambda_k\,\theta_k^{\text{last}}}{\sum_k n_k\lambda_k} ,$$
so a slow client still counts fully, in proportion to its (group-reweighted) data.

**Effective spurious correlation.** The server's training distribution weights client $k$ by its number of updates
$u_k$, so the share of minority-group data it sees, and the correlation it effectively trains on, are
$$\text{minority share}=\frac{\sum_k u_k m_k}{\sum_k u_k n_k},\qquad \rho_{\text{eff}}=1-\frac{\sum_k u_k m_k}{\sum_k u_k n_k}.$$
With no slow clients $\rho_{\text{eff}}=\rho$. If the minority clients are 5× slower, $u_k$ drops 5× for exactly
the clients with $m_k>0$, and $\rho_{\text{eff}}$ rises from 0.95 to 0.988.
""")
code(r"""
def async_fl(data, parts, horizon, *, slow=(), slow_factor=5.0, agg="fedasync", alpha=0.5, local_epochs=1,
             lr=0.05, wd=1e-2, momentum=0.0, bs=32, spare=None, spare_time=3.0, eval_every=5.0, seed=0,
             rate_correct=False, spare_kw=None, log=print):
    tr = data["train"]; X, y, s = tr
    gen = torch.Generator().manual_seed(seed); rng = np.random.default_rng(seed)
    model = new_model(seed); w = get_vec(model); version = 0
    n_cl = len(parts)
    dur = np.array([slow_factor if k in slow else 1.0 for k in range(n_cl)])          # tau_k
    events = [(dur[k] * (1 + 0.05 * rng.random()), k, 0, w.clone()) for k in range(n_cl)]  # (arrival, k, v0, theta)
    sw = [None] * n_cl; mass = np.ones(n_cl)                                           # lambda_k
    cache = [w.clone() for _ in range(n_cl)]; size = np.array([len(p) for p in parts], float)
    counts = np.zeros(n_cl, int)                                                       # u_k
    done_spare = spare is None
    hist, next_eval = [], eval_every
    while True:
        events.sort(key=lambda e: e[0])
        t, k, v0, w0 = events.pop(0)                       # next arrival
        while next_eval <= min(t, horizon) + 1e-9:
            set_vec(model, w); ev = _eval_point(model, data, hist, next_eval)
            log(f"async t={next_eval:.0f}: WGA {ev['wga']:.3f} minority {ev['minority']:.3f}")
            next_eval += eval_every
        if t > horizon:
            break
        if not done_spare and t >= spare_time:             # SPARE from the current server model
            set_vec(model, w)
            probs = [predict(model, X[p], probs=True).numpy() for p in parts]
            ys = [y[p].numpy() for p in parts]
            if spare == "client":
                ws = [spare_weights(pr, yy, seed=seed, **(spare_kw or {}))[0] for pr, yy in zip(probs, ys)]
            else:
                ws, _ = fed_spare_weights(probs, ys, seed=seed, **(spare_kw or {}))
                m = np.array([x.sum() for x in ws]); mass = m / m.mean()            # lambda_k = A_k / mean A
            sw = [torch.tensor(x, dtype=torch.float) for x in ws]
            done_spare = True
        set_vec(model, w0)                                 # the client trains from the model it downloaded
        p = parts[k]
        sgd_train(model, X[p], y[p], lr=lr, wd=wd, momentum=momentum, bs=bs, epochs=local_epochs, weights=sw[k],
                  gen=gen)
        wk = get_vec(model); counts[k] += 1
        if agg == "ace":                                   # group-weighted cache
            cache[k] = wk
            wt = size * mass
            w = sum(float(a) * c for a, c in zip(wt / wt.sum(), cache))
        else:                                              # FedAsync mixing
            a = alpha * mass[k] / math.sqrt(1 + (version - v0))
            if rate_correct:                               # 1/rate scaling
                rate = counts / max(t, 1e-9)
                a *= rate.mean() / max(rate[k], 1e-9)
            a = min(0.9, a)
            w = (1 - a) * w + a * wk
        version += 1
        events.append((t + dur[k] * (1 + 0.05 * rng.random()), k, version, w.clone()))
    m_k, n_k = minority_counts(tr, parts)
    eff_minority = float((counts * m_k).sum() / (counts * n_k).sum())
    return dict(hist=hist, **_summary(hist), counts=counts.tolist(), eff_minority_share=eff_minority,
                eff_spurious_corr=1 - eff_minority)

# rho_eff by hand for the concentrated split, minority clients 5x slower over a horizon of 100:
m_k, n_k = minority_counts(data95["train"], partition(data95["train"], 10, "concentrated", seed=0))
u_k = np.array([19, 19] + [97] * 8)                        # update counts our runs logged
print("rho_eff (minority clients slow) =", round(1 - (u_k * m_k).sum() / (u_k * n_k).sum(), 4),
      "| no slow clients:", round(1 - m_k.sum() / n_k.sum(), 4))
""")

# ===================================================================================================== 12 sweep
md(r"""
## 12. Experiment B (optional): FedAvg learning-rate check

With correct (parallel) FedAvg, each round makes far less progress than a centralized epoch: ten one-epoch client runs
are averaged, and federated SPARE puts about 83% of the aggregation weight on the two minority clients. We compared
three local optimizers for 30 rounds at $\rho=0.995$ (seed 0) and kept plain SGD with $\eta=0.05$, the only one that
reached a non-zero validation WGA. Our balanced test accuracy with federated SPARE after 30 rounds:
$\eta=10^{-2}$ with momentum 0.9 → 0.62; **$\eta=0.05$, no momentum → 0.67**; $\eta=3\cdot10^{-3}$ with momentum 0.9 → 0.45.
""")
code(r"""
if RUN_B:
    os.makedirs(f"{RESULTS}/sweep", exist_ok=True)
    parts995 = partition(data995["train"], 10, "concentrated", seed=0)
    for lr, mom in [(1e-2, 0.9), (5e-2, 0.0), (3e-3, 0.9)]:
        for sp in (None, "federated"):
            r = run_once(f"{RESULTS}/sweep/{sp}_lr{lr}_m{mom}.json",
                         lambda: fedavg(data995, parts995, rounds=SWEEP_ROUNDS, lr=lr, momentum=mom, wd=1e-2, spare=sp,
                                        spare_round=1, eval_every=EVERY if QUICK else 5, seed=0, log=lambda m: None))
            traj = [(t, round(e["val_wga"], 2), round(e["balanced"], 2)) for t, e in r["hist"]]
            print(f"spare={sp} lr={lr} momentum={mom}: (round, val WGA, balanced test acc) {traj}")
""")

# ===================================================================================================== 13 grid
md(r"""
## 13. Experiment C: the federated grid ($\rho=0.95$, concentrated split, 10 clients)

| Job | Tests |
|---|---|
| `central_erm`, `central_spare` | references (centralized protocol of §7) |
| `fedavg_erm` / `_localspare` / `_fedspare` | does group inference have to be federated? |
| `async_erm_{none,maj,min}slow` | asynchrony with plain training; which clients are slow |
| `async_erm_rate_minslow` | client-fair correction alone |
| `async_fedspare_{none,maj,min}slow` | asynchrony with group-robust training |
| `async_fedspare_ace_minslow` | ours: federated SPARE + group-weighted cache |
| `async_fedspare_rate_minslow` | ours: federated SPARE + 1/rate scaling |

"Slow" means 5× slower: `MIN` = clients 0 and 1 (which hold all the minority data), `MAJ` = clients 8 and 9 (majority
data only). FedAvg: 100 rounds; async: horizon 100. Plain SGD $\eta=0.05$, $\lambda=10^{-2}$, batch 32, 1 local epoch.
In full mode each job takes about 4–11 minutes on one CPU core.
""")
code(r"""
MIN, MAJ = (0, 1), (8, 9)
JOBS = [  # (name, kind, kwargs)
    ("central_erm", "central", dict(method="erm")),
    ("central_spare", "central", dict(method="spare")),
    ("fedavg_erm", "fedavg", dict(spare=None)),
    ("fedavg_localspare", "fedavg", dict(spare="client")),
    ("fedavg_fedspare", "fedavg", dict(spare="federated")),
    ("async_erm_noneslow", "async", dict(slow=())),
    ("async_erm_majslow", "async", dict(slow=MAJ)),
    ("async_erm_minslow", "async", dict(slow=MIN)),
    ("async_erm_rate_minslow", "async", dict(slow=MIN, rate_correct=True)),
    ("async_fedspare_noneslow", "async", dict(spare="federated", slow=())),
    ("async_fedspare_majslow", "async", dict(spare="federated", slow=MAJ)),
    ("async_fedspare_minslow", "async", dict(spare="federated", slow=MIN)),
    ("async_fedspare_ace_minslow", "async", dict(spare="federated", slow=MIN, agg="ace")),
    ("async_fedspare_rate_minslow", "async", dict(spare="federated", slow=MIN, rate_correct=True)),
]
FL = dict(lr=0.05, wd=1e-2, momentum=0.0, bs=32, local_epochs=1)

def run_job(name, kind, kw, seed):
    quiet = lambda m: None
    if kind == "central":
        c = central(data95, kw["method"], epochs=C_CENTRAL_EPOCHS[kw["method"]], lr=1e-3, wd=1e-2, momentum=0.9,
                    seed=seed, log=quiet)
        return dict(selected=c, final=c)
    parts = partition(data95["train"], 10, "concentrated", seed=seed)
    if kind == "fedavg":
        return fedavg(data95, parts, rounds=ROUNDS, spare_round=2, eval_every=EVERY, seed=seed, log=quiet, **FL, **kw)
    return async_fl(data95, parts, horizon=HORIZON, slow_factor=5.0, alpha=0.5, spare_time=3.0, eval_every=EVERY,
                    seed=seed, log=quiet, **FL, **kw)

if RUN_C:
    os.makedirs(f"{RESULTS}/fl", exist_ok=True)
    todo = [(seed, job) for seed in FL_SEEDS for job in JOBS]
    for i, (seed, (name, kind, kw)) in enumerate(todo):
        if i % N_WORKERS != WORKER:
            continue
        r = run_once(f"{RESULTS}/fl/{name}_s{seed}.json", lambda: dict(run_job(name, kind, kw, seed), name=name, seed=seed))
        e = r["selected"]
        print(f"{name:28s} s{seed}: WGA {100*e['wga']:5.1f}  minority {100*e['minority']:5.1f}"
              + (f"  rho_eff {r['eff_spurious_corr']:.3f}  updates {r['counts']}" if "counts" in r else "")
              + f"  ({r['minutes']:.1f} min)")
""")

# ===================================================================================================== 14 results
md(r"""
## 14. Results

The cell below aggregates whatever runs exist in `RESULTS/fl/` (mean ± std over seeds) and prints them next to our
numbers (2 seeds, `COLOURS = "ours"`, full mode). Our runs had unseeded model initialization (pitfall 2 in §3), so
your numbers will agree with ours **within the seed-to-seed spread, not digit for digit**. Runs of *this* notebook are
deterministic: the same seed, torch version and thread count give identical results.
""")
code(r"""
OURS = {  # our reported numbers: (WGA mean, std), (minority acc mean, std), rho_eff; full mode, seeds 0-1
    "central_erm": ((6.3, 0.6), (52.3, 2.7), None), "central_spare": ((89.9, 2.1), (95.8, 0.3), None),
    "fedavg_erm": ((0.0, 0.0), (14.5, 6.3), None), "fedavg_localspare": ((0.9, 1.2), (40.2, 7.3), None),
    "fedavg_fedspare": ((89.5, 0.9), (94.9, 0.2), None),
    "async_erm_noneslow": ((0.0, 0.0), (3.8, 5.4), 0.950), "async_erm_majslow": ((0.0, 0.0), (11.7, 0.5), 0.941),
    "async_erm_minslow": ((0.0, 0.0), (0.0, 0.0), 0.988), "async_erm_rate_minslow": ((0.0, 0.0), (0.0, 0.0), 0.988),
    "async_fedspare_noneslow": ((90.5, 2.3), (95.4, 0.8), 0.950), "async_fedspare_majslow": ((88.9, 1.8), (94.7, 0.7), 0.941),
    "async_fedspare_minslow": ((10.3, 13.4), (46.4, 22.1), 0.988),
    "async_fedspare_ace_minslow": ((87.7, 0.7), (94.0, 0.9), 0.988),
    "async_fedspare_rate_minslow": ((74.5, 0.6), (89.9, 0.6), 0.988),
}
R = {}
for name, _, _ in JOBS:
    rs = [json.load(open(f"{RESULTS}/fl/{name}_s{s}.json")) for s in FL_SEEDS
          if os.path.exists(f"{RESULTS}/fl/{name}_s{s}.json")]
    if rs:
        R[name] = dict(wga=[100 * r["selected"]["wga"] for r in rs], minority=[100 * r["selected"]["minority"] for r in rs],
                       eff=[r["eff_spurious_corr"] for r in rs if "eff_spurious_corr" in r])
print(f"{'job':28s} {'WGA (this run)':>16s} {'WGA (ours)':>12s} {'minority (this run)':>20s} {'minority (ours)':>16s} {'rho_eff':>8s}")
for name, v in R.items():
    (ow, osd), (om, omsd), oe = OURS[name]
    eff = "%.3f" % np.mean(v["eff"]) if v["eff"] else "—"
    ours_w, ours_m = "%.1f ± %.1f" % (ow, osd), "%.1f ± %.1f" % (om, omsd)
    print(f"{name:28s} {fmt(v['wga']):>16s} {ours_w:>12s} {fmt(v['minority']):>20s} {ours_m:>16s} {eff:>8s}")
""")
code(r"""
# Figure 1: worst-group accuracy of the rows in our summary table (this run's numbers)
rows = [("Central\nERM", "central_erm"), ("Central\nSPARE", "central_spare"),
        ("FedAvg +\nlocal SPARE", "fedavg_localspare"), ("FedAvg +\nfed. SPARE", "fedavg_fedspare"),
        ("Async ERM\n+ rate corr.\n(minority slow)", "async_erm_rate_minslow"),
        ("Async +\nfed. SPARE\n(majority slow)", "async_fedspare_majslow"),
        ("Async +\nfed. SPARE\n(minority slow)", "async_fedspare_minslow"),
        ("Ours:\n+ 1/rate\n(minority slow)", "async_fedspare_rate_minslow"),
        ("Ours:\n+ group cache\n(minority slow)", "async_fedspare_ace_minslow")]
palette = {"central": "#9aa0a6", "fedavg": "#4c78a8", "async": "#e45756", "ours": "#54a24b"}
kind = lambda lab, key: "ours" if lab.startswith("Ours") else key.split("_")[0]
rows = [(l, k) for l, k in rows if k in R]
if rows:
    from matplotlib.patches import Patch
    fig, ax = plt.subplots(figsize=(10, 3.8))
    mean = [np.mean(R[k]["wga"]) for _, k in rows]
    err = [np.std(R[k]["wga"], ddof=1) if len(R[k]["wga"]) > 1 else 0 for _, k in rows]
    ax.bar(range(len(rows)), mean, yerr=err, color=[palette[kind(l, k)] for l, k in rows], capsize=3)
    for i, (v, e) in enumerate(zip(mean, err)):
        ax.text(i, v + e + 1.5, f"{v:.1f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(rows))); ax.set_xticklabels([l for l, _ in rows], fontsize=7)
    ax.set_ylabel("worst-group accuracy (%)"); ax.set_ylim(0, 105)
    ax.legend(handles=[Patch(color=c, label=n) for n, c in palette.items()], fontsize=7, ncol=4, loc="upper right")
    ax.set_title(f"SpuCoMNIST, rho = 0.95, minority data on 2 of 10 clients ({MODE} mode, mean ± std over seeds)",
                 fontsize=9)
    plt.tight_layout(); plt.show()

# Figure 2: effective correlation vs worst-group accuracy for the async runs
series = [("async ERM", ["async_erm_noneslow", "async_erm_majslow", "async_erm_minslow"], "#f2a3a3", "o", -0.0007),
          ("async ERM + rate corr. (client-fair)", ["async_erm_rate_minslow"], "#f2a3a3", "x", 0.0007),
          ("async + fed. SPARE", ["async_fedspare_noneslow", "async_fedspare_majslow", "async_fedspare_minslow"],
           "#e45756", "o", 0.0),
          ("ours: + 1/rate scaling", ["async_fedspare_rate_minslow"], "#54a24b", "^", 0.0),
          ("ours: + group-weighted cache", ["async_fedspare_ace_minslow"], "#54a24b", "s", 0.0)]
if any(k in R and R[k]["eff"] for _, ks, _, _, _ in series for k in ks):
    fig, ax = plt.subplots(figsize=(6, 3.6))
    for lab, ks, col, mk, dx in series:
        ks = [k for k in ks if k in R and R[k]["eff"]]
        if ks:
            ax.scatter([np.mean(R[k]["eff"]) + dx for k in ks], [np.mean(R[k]["wga"]) for k in ks], color=col,
                       marker=mk, s=45, label=lab)
    ax.set_xticks([0.941, 0.950, 0.988])
    ax.set_xticklabels(["0.941\n(majority slow)", "0.950\n(none slow)", "0.988\n(minority slow)"], fontsize=7)
    ax.set_xlabel(r"effective spurious correlation $\rho_{eff}$"); ax.set_ylabel("WGA (%)"); ax.set_ylim(-5, 100)
    ax.legend(fontsize=7, loc="center left")
    ax.set_title("At the same rho_eff, the aggregation rule decides WGA", fontsize=9)
    plt.tight_layout(); plt.show()
""")
md(r"""
### What the numbers say (full mode, our runs)

1. **Group inference must be federated.** Client-local SPARE gets 0.9% WGA under the concentrated split; federated SPARE
   gets 89.5%, matching centralized SPARE (89.9%).
2. **Asynchrony erases minorities that live on slow devices.** With federated SPARE, WGA is 88.9% when the slow clients
   hold majority data but 10.3% when they hold the minority data, as $\rho_{\text{eff}}$ rises from 0.95 to 0.988.
3. **Client-fair correction alone is not enough.** 1/rate scaling on plain ERM stays at 0% WGA. Combined with federated
   SPARE it recovers 74.5% (1/rate scaling) and 87.7% (group-weighted cache).

**Caveats.** 2 seeds; the minority-slow baseline varies a lot between seeds (0.8 and 19.8); model selection uses a
group-labelled validation set at the server; FedAsync without a cache is unstable (the final checkpoint is often
much worse than the selected one, see the `final` field in each JSON file).
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
    "language_info": {"name": "python"}})
nbf.write(nb, "../spuco_fl_experiments.ipynb")
print("cells:", len(cells))
