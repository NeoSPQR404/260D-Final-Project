# SpuCo Coresets and Slow Clients

Data selection (coresets) under spurious correlations, and a "give slow clients less work" extension of the
asynchronous-FL project in [`../SpuCo Federated Learning`](../SpuCo%20Federated%20Learning).
Everything in this folder is self-contained: it doesn't import or change the other folders.

> **Status:** preliminary. 2 seeds per training row (3 for the selection diagnostics), one toy dataset (SpuCoMNIST).
> Every number in the reports is generated from the files in `results/`; none is typed by hand.

**Start here:** [`reports/one_page.pdf`](reports/one_page.pdf) is a one-page, no-background summary.
The longer write-ups are [`reports/taskA_summary.pdf`](reports/taskA_summary.pdf) and
[`reports/taskB_extended_summary.pdf`](reports/taskB_extended_summary.pdf).

---

## 1. The idea in plain words

* **Shortcuts.** In SpuCoMNIST each digit class (0/1, 2/3, 4/5, 6/7, 8/9) mostly appears on "its own" background colour.
  A model can score well by reading the colour instead of the digit, and then fails on the rare images that break the
  pattern (the **minority groups**). We measure **worst-group accuracy (WGA)**: accuracy on the hardest of the 25
  (class × colour) groups.
* **SPARE** (Yang et al., AISTATS'24) finds those rare examples without labels. After about 1 epoch the model only
  "sees" colour, so k-means on its softmax outputs (per class) separates the groups; small clusters are then upsampled.
* **Task A: centralized.** If we train on a small, smartly chosen subset of the data (a *coreset*), do we lose the
  minority groups?
* **Task B: asynchronous FL.** This extends the teammate's project. When the minority data lives on slow devices, async
  FL barely hears it. Instead of fixing that on the server, can we let the slow devices do **less work per round**
  (e.g. train on a coreset) so they report as often as everyone else?

## 2. What we found

**Task A** (`reports/taskA_summary.pdf`)

1. **CRAIG** (weighted facility-location coreset) *does* pick the rare examples, because they are isolated in
   gradient space. It keeps about 50% of them at a 5% budget, against 5% for random. But its weights shrink them
   back to their original ≈ 5% share, so the subset is exactly as biased as the full data.
2. **EPIC** (drop isolated points as suspected poisons) *deletes* them: about 76% of what its filter removes are
   minority examples.
3. **Fix:** give every SPARE-inferred cluster its own budget (a partition matroid). With 5% of the data at
   correlation 0.99, WGA is close to full-data SPARE (stratified random 69.8, GC-FL 62.2, full SPARE 70.6; random 5%
   gets 0.4). Whether you then pick with facility location (GC-FL) or at random inside each cluster matters only when
   the budget is very tight.

**Task B** (`reports/taskB_extended_summary.pdf`). Correlation 0.95, 10 clients, all minority data on clients
0–1, which are 5× slower.

| Slow-client / server policy | WGA (%) |
|---|---|
| Control: slow clients hold only majority data | 90.4 ± 1.4 |
| No fix (async + federated SPARE) | 1.4 ± 0.2 |
| Server: 1/rate scaling | 63.0 ± 4.6 |
| Server: group-weighted cache | 85.7 ± 4.8 |
| Slow clients: fewer local steps (loss scaled) | **89.5 ± 0.5** |
| Slow clients: stratified random subset | 85.9 ± 4.3 |
| Slow clients: GC-FL coreset (ours) | 79.6 ± 0.1 |
| Slow clients: EPIC-style subset | 61.7 ± 7.3 |

Full table with ρ_eff, update counts and selection cost: [`reports/tables/taskB_aligned.md`](reports/tables/taskB_aligned.md).

* **Less work fixes the cause:** WGA goes from 1.4 to about 90, as good as the best server-side fix.
* **But the simplest version wins.** Our coreset has to compute model outputs on all local data to choose its subset.
  That costs the slow clients time (67 updates instead of 93), so plain "fewer local steps" does better.
* **EPIC-style selection hurts again:** it throws away minority mass on the client.

## 3. How this relates to the `SpuCo Federated Learning` folder

`fl/simulator.py` is a **reimplementation** of the teammate's async-FL protocol, written after reading his notebook.
It has the same SGD settings (lr 0.05, no momentum, wd 1e-2, batch 32), the same FedAsync mixing
`a = min(0.9, 0.5·λ_k/sqrt(1+staleness))`, class-normalised federated-SPARE weights, SPARE at t = 3, horizon 100,
and ties in model selection go to the latest checkpoint. It reproduces his ρ_eff values exactly (0.941 / 0.988) and
his main WGA gap (90.4 vs 1.4). Our numbers for his own fixes differ somewhat (1/rate scaling 63.0 vs his 74.5;
cache 85.7 vs his 87.7), so **don't mix rows from the two codebases in one table**.

What is new here: slow-client policies (`--slow_policy`), selection cost charged to the client's simulated clock,
a weighted ρ_eff (minority mass of the data a client actually trains on), gradient-alignment logging, and a `--comm`
flag for communication time (default 0 = compute-only timing).

## 4. Folder layout

| Path | What it is |
|---|---|
| `data.py` | Builds SpuCoMNIST with the `spuco` package (seeded) and caches it as tensors in `data/cache/`. Group id = class × 5 + colour; minority = colour ≠ class. |
| `models.py` | LeNet (same backbone as `spuco.models.LeNet`) + linear head. |
| `train.py` | Central training with per-example sampling weights; test metrics at the best-validation-WGA epoch. |
| `spare.py` | SPARE: per-class k-means with silhouette-selected k; federated k-means (clients send only per-centroid sums/counts). |
| `selection/facility_location.py` | Facility location solved by lazy greedy (exact) or stochastic greedy; CRAIG weights = cluster sizes. |
| `selection/methods.py` | All selection methods behind one interface: random, CRAIG (± weights), EPIC, EL2N-easy/hard, GC-FL (partition matroid over inferred clusters), stratified random, oracle, and "+SPARE" re-weighting. |
| `fl/simulator.py` | Event-driven async-FL simulator (v2, teammate's protocol) with slow-client policies. `fl/simulator_v1.py` is the earlier version, kept only because `results/taskB/feasibility.jsonl` came from it. |
| `experiments/` | One script per experiment (see §6) and the job lists that were actually run. |
| `analysis/` | `make_tables.py` → `reports/tables/*.md`; `make_figures.py` → `figures/`; `build_reports.py` fills the report templates in `reports/src/` and runs pandoc to make the PDFs. |
| `results/` | Raw results, one JSON row per run with its full config (`*.jsonl`). |
| `figures/`, `reports/` | Generated figures, tables and reports (do not edit the generated `.md`; edit `reports/src/`). |

## 5. Setup

```bash
cd "SpuCo Coresets and Slow Clients"
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python data.py 0.95      # downloads MNIST and builds/caches SpuCoMNIST (about 15 s per split)
python data.py 0.99
```

* CPU is enough. Each process uses `TORCH_THREADS` threads (default 2), so several runs can share a laptop.
  MPS crashed with torch 2.15 on macOS 14; set `USE_MPS=1` to try it.
* `spuco 2.0.3` calls `matplotlib.cm.get_cmap`, which matplotlib ≥ 3.9 removed; `data.py` restores it before importing spuco.
* For the PDFs you need `pandoc` and `xelatex`.

## 6. Reproducing the results

Scripts skip rows that already exist in their output file, so they can be stopped and resumed.
Times are rough, on an M3 Pro CPU with 2 threads per process.

```bash
# Central references: ERM / SPARE on full data (about 2 min per run)
python experiments/central_refs.py --corr 0.99 --seeds 0 1 --warmup 1 --methods erm spare
python experiments/central_refs.py --corr 0.95 --seeds 0 1 --warmup 1 --methods spare

# Task A: selection diagnostics, no training (about 3 min per seed)
python experiments/taskA_diagnostics.py --corr 0.95 --seeds 0 1 2

# Task A: train on the subsets (equal-step protocol; about 3-5 min per run)
python experiments/taskA_train.py --corr 0.99 --seeds 0 1 --budgets 0.05 0.1 \
    --methods random+spare craig+spare epic epic+spare strat_random_equal gcfl_equal
python experiments/taskA_train.py --corr 0.95 --seeds 0 1 --budgets 0.05 0.02 \
    --methods random+spare craig+spare strat_random_equal gcfl_equal

# Task B: one async-FL run (about 12-20 min at horizon 100)
python experiments/taskB_run.py --name "+GC-FL coreset (slow)" --slow_policy gcfl --seed 0
# ... or a whole job list, N runs in parallel:
python experiments/run_jobs.py experiments/taskB_gate_jobs.txt 4 gate     # reproduction check
python experiments/run_jobs.py experiments/taskB_main_jobs.txt 5 main     # all Task B rows

# Tables, figures, reports
python analysis/make_tables.py && python analysis/make_figures.py
python analysis/build_reports.py A B G     # G = reports/one_page.pdf
```

Useful `taskB_run.py` flags: `--placement fast` (slow clients hold only majority data), `--server plain|rate|cache`,
`--slow_policy full|random|craig|epic|gcfl|strat_random|oracle_gcfl|fewer_steps`, `--coreset_frac 0.2`,
`--coreset_loss_scale 1` (CRAIG-style step scaling), `--reselect_every 5` (0 = static subset), `--comm` (communication
time per round), `--clock epochs|samples`, `--log_grad 1`.

## 7. Design choices and assumptions (also stated in the reports)

* **Correlation:** Task A trains at 0.99. With our recipe (SGD lr 0.01) full-data ERM is already fairly robust at
  0.95 (WGA ≈ 77), so effects are hard to see there. The teammate's 6.3 used lr 0.001. Task B uses his setting
  (0.95), because async FL doesn't train within budget at ≥ 0.99.
* **Equal-step protocol (Task A):** every subset is trained for the SGD steps of 20 full-data epochs. With equal
  *epochs*, a 5% subset would get about 1 epoch of updates, and undertraining would hide the selection effect.
* **Weights** are used as sampling probabilities (as SPARE does). GC-FL weight = points a medoid represents ×
  SPARE's 1/|cluster|^p.
* **EPIC** is approximated by facility-location medoids per class with singleton clusters dropped (up to 3 rounds).
* **Simulated time (Task B):** 1 unit = one fast-client local epoch. A round on m of n_k local samples costs m/n_k of
  a full epoch × slow factor. Selection cost = a forward pass over local data (1/3 of a training step per example,
  charged only to model-dependent policies) + measured greedy time. No communication cost by default.
* **Superseded results:** an early run of the random / stratified-random rows wrongly charged them a forward pass.
  Those rows were rerun; the old ones are kept in `results/taskB/aligned_superseded.jsonl`.

## 8. Limitations

Toy dataset with a very easy shortcut; 2 seeds; small validation minority groups (noisy model selection);
compute-only timing; everything depends on SPARE recovering the groups cleanly (with a 2–5 epoch warm-up, the
minority recall of the inferred clusters drops to 63% and 24%).
