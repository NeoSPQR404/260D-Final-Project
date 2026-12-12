# SpuCo Coresets and Slow Clients

Data selection (coresets) under spurious correlations, and a "give slow clients less work" extension of the
asynchronous-FL project in [`../SpuCo Federated Learning`](../SpuCo%20Federated%20Learning).
Everything in this folder is self-contained: it doesn't import or change the other folders.

> **Status:** preliminary. 3 seeds for the key Task A rows and all follow-up experiments (2 for Task B), one toy dataset (SpuCoMNIST).
> Every number in the reports is generated from the files in `results/`; none is typed by hand.

**Final report section (Method 3):** [`reports/final/paper.pdf`](reports/final/paper.pdf) (LaTeX source `reports/final/paper.tex`; internal review in `docs/REVIEW.md`).

**Earlier summaries:** [`reports/one_page.pdf`](reports/one_page.pdf) is a one-page, no-background summary.
The longer write-ups are [`reports/taskA_summary.pdf`](reports/taskA_summary.pdf),
[`reports/taskB_extended_summary.pdf`](reports/taskB_extended_summary.pdf) and, for the follow-up experiments,
[`reports/extensions_summary.pdf`](reports/extensions_summary.pdf).
**Slides** for our part: [`slides/subset_selection_deck.html`](slides/subset_selection_deck.html) (open in a browser,
press N for speaker notes) or one PNG per slide in [`slides/png/`](slides/png) (the PNGs are exported by hand and may lag the HTML deck).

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
   correlation 0.99, WGA matches full-data SPARE (3 seeds: stratified random 70.8, GC-FL 58.8, full SPARE 69.3;
   random 5% gets 0.2). Whether you then pick with facility location (GC-FL) or at random inside each cluster matters only when
   the budget is very tight.

**Task B** (`reports/taskB_extended_summary.pdf`). Correlation 0.95, 10 clients, all minority data on clients
0–1, which are 5× slower.

| Slow-client / server policy | WGA, best val. checkpoint (%) | Mean test WGA, t ≥ 55 (%) |
|---|---|---|
| Control: slow clients hold only majority data | 90.4 ± 1.4 | 87.9 ± 0.6 |
| No fix (async + federated SPARE) | 1.4 ± 0.2 | 0.4 ± 0.2 |
| Server: 1/rate scaling | 63.0 ± 4.6 | 45.8 ± 15.0 |
| Server: group-weighted cache | 85.7 ± 4.8 | 65.6 ± 1.0 |
| Slow clients: fewer local steps (loss scaled) | **89.5 ± 0.5** | **76.3 ± 1.3** |
| Slow clients: stratified random subset | 85.9 ± 4.3 | 64.4 ± 13.9 |
| Slow clients: GC-FL coreset (ours) | 79.6 ± 0.1 | 56.0 ± 9.1 |
| Slow clients: EPIC-style subset | 61.7 ± 7.3 | 24.0 ± 10.4 |

Async training oscillates strongly between checkpoints (single checkpoints often fall back to 0 WGA), so the
best-validation checkpoint flatters every row; the late-window mean (no model selection) is the fairer comparison.

Full table with ρ_eff, update counts and selection cost: [`reports/tables/taskB_aligned.md`](reports/tables/taskB_aligned.md).

* **Less work helps most:** fewer local steps on the slow clients keeps 76.3 WGA on average over the second half of
  training, vs 65.6 for the best server-side fix (cache), and reaches 80% WGA sooner (t = 35–40 vs 65). It is still
  unstable: one seed's final checkpoint is back at 0.
* **But the simplest version wins.** Our coreset has to compute model outputs on all local data to choose its subset.
  That costs the slow clients time (67 updates instead of 93), so plain "fewer local steps" does better.
* **EPIC-style selection hurts again:** it throws away minority mass on the client.

**Follow-up experiments** (`reports/extensions_summary.pdf`, slide 5). Task A only works if SPARE finds the groups,
so we tested what breaks label-free group inference (corr 0.95, 3 seeds):

| Experiment | Finding |
|---|---|
| E1: when to cluster (S2L idea, lecture 11) | A 5-epoch snapshot finds only 20% of minority images; clustering the 0–5 epoch **trajectory** finds 99%. At a 2% budget the quota goes from 36.6 back to 80.8 WGA, matching the hand-tuned 1-epoch warm-up (79.0); a 48× smaller proxy model gives 75.0. |
| E2: label noise (CRUST/EPIC, lecture 11) | A flipped label looks exactly like a minority image, so SPARE spends 41% of its weight on wrong labels and drops from 88.0 to 67.7 WGA. A loss-based noise filter deletes the whole minority (0 WGA); our filter (only inside SPARE's minority clusters: an example that one class other than its label dominates throughout epochs 2–5; no colour or group labels) gets 80.9 (oracle 83.9). |
| E3: data for pruning (lecture 12, with the pruning folder) | After pruning 90% of an ERM LeNet's weights, fine-tuning on a group-balanced 5% subset gives 80.4 WGA vs 72.3 for all data and 62.2 for a random 5%. SNIP scored on a random batch drops WGA to 14.6 before fine-tuning. |

Caveat: E1/E2 fix SPARE's power to p = 1 (its default rule squares the weights of classes whose silhouette is below
0.9, which made the trajectory results unstable; in E2 this changes only seed 2), E2's filter threshold was chosen on
2 seeds with the noise labels visible, and all seeds share one noise draw. E3 keeps SPARE's default rule, and its
seed 2 fails for that reason. Details and per-seed numbers are in the report.

## 3. How this relates to the `SpuCo Federated Learning` folder

`fl/simulator.py` is a **reimplementation** of the teammate's async-FL protocol, written after reading his notebook.
It has the same SGD settings (lr 0.05, no momentum, wd 1e-2, batch 32), the same FedAsync mixing
`a = min(0.9, 0.5·λ_k/sqrt(1+staleness))`, class-normalised federated-SPARE weights, SPARE at t = 3, horizon 100,
and ties in model selection go to the latest checkpoint. It matches his ρ_eff values (0.941 / 0.988), but these
depend only on the data split and the clock, so that confirms the split and timing, not the training. The WGA gap
reproduces qualitatively (ours 90.4 vs 1.4; his 88.9 vs 10.3). Our numbers for his own fixes differ somewhat
(1/rate scaling 63.0 vs his 74.5; cache 85.7 vs his 87.7), so **don't mix rows from the two codebases in one table**.

What is new here: slow-client policies (`--slow_policy`), selection cost charged to the client's simulated clock,
a weighted ρ_eff (minority mass of the data a client actually trains on), gradient-alignment logging, and a `--comm`
flag for communication time (default 0 = compute-only timing).

## 4. Folder layout

| Path | What it is |
|---|---|
| `data.py` | Builds SpuCoMNIST with the `spuco` package (seeded) and caches it as tensors in `data/cache/`. Group id = class × 5 + colour; minority = colour ≠ class. |
| `models.py` | LeNet (same backbone as `spuco.models.LeNet`) + linear head. |
| `train.py` | Central training with per-example sampling weights; test metrics at the best-validation-WGA epoch. |
| `spare.py` | SPARE: per-class k-means with silhouette-selected k; federated k-means (clients send per-centroid sums/counts, plus 50 softmax vectors per client and class for the k-means++ initialisation). |
| `selection/facility_location.py` | Facility location solved by lazy greedy (exact) or stochastic greedy; CRAIG weights = cluster sizes. |
| `selection/methods.py` | All selection methods behind one interface: random, CRAIG (± weights), EPIC, EL2N-easy/hard, GC-FL (partition matroid over inferred clusters), stratified random, oracle, and "+SPARE" re-weighting. |
| `fl/simulator.py` | Event-driven async-FL simulator (v2, teammate's protocol) with slow-client policies. `fl/simulator_v1.py` is the earlier version, kept only because `results/taskB/feasibility.jsonl` came from it. |
| `experiments/` | One script per experiment (see §6) and the job lists that were actually run. |
| `analysis/` | `make_tables.py` → `reports/tables/*.md`; `make_figures.py` → `figures/`; `build_reports.py` fills the report templates in `reports/src/` and runs pandoc to make the PDFs. |
| `results/` | Raw results, one JSON row per run with its full config (`*.jsonl`). `*_superseded.jsonl` hold rows replaced after a bug fix, kept for provenance. |
| `experiments/ext_*.py` | Follow-up experiments: `ext_common.py` (trajectories, grouping, label noise, noise filters), `ext_traj_purity.py` (group-inference diagnostics), `ext_train.py` (E1/E2 training), `ext_prune.py` (E3). Job lists `ext_train_jobs*.txt`, runner `run_ext_jobs.sh`. |
| `analysis/ext_analysis.py`, `analysis/build_ext_report.py` | Tables/figures/numbers for the follow-ups → `reports/extensions_summary.pdf`. |
| `slides/` | Slide deck for our part: `analysis/make_html_deck.py` fills `slides/src/subset_deck.template.html` with numbers from `results/`; `slides/png/` has one image per slide. |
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
# Task A, every reported row: central references, diagnostics (all tags), subset training
# (the exact commands, reconstructed from the configs stored in the result rows)
zsh experiments/taskA_jobs.sh

# Task B: one async-FL run (about 12-20 min at horizon 100)
python experiments/taskB_run.py --name "+GC-FL coreset (slow)" --slow_policy gcfl --seed 0
# ... or a whole job list, N runs in parallel:
python experiments/run_jobs.py experiments/taskB_gate_jobs.txt 4 gate     # reproduction check
python experiments/run_jobs.py experiments/taskB_main_jobs.txt 5 main     # all Task B rows
python experiments/run_jobs.py experiments/taskB_rerun_jobs.txt 4 rerun   # random / strat. random rows (cost fix)
# taskB_feasibility*_jobs.txt are simulator-v1 jobs: see their header, do not run them on the current code.

# Tables, figures, reports
python analysis/make_tables.py && python analysis/make_figures.py
python analysis/build_reports.py A B G     # G = reports/one_page.pdf

# Follow-up experiments (E1-E3)
for c in "0.95 0.0" "0.95 0.02" "0.95 0.05" "0.99 0.0" "0.99 0.01"; do set -- ${=c}   # zsh word split
  python experiments/ext_traj_purity.py --corr $1 --eta $2; done          # group-inference diagnostics
experiments/run_ext_jobs.sh experiments/ext_train_jobs.txt 4 ext_train.py   # E1/E2 training (default SPARE power)
experiments/run_ext_jobs.sh experiments/ext_train_jobs2.txt 4 ext_train.py  # E1 with p = 1
experiments/run_ext_jobs.sh experiments/ext_train_jobs3.txt 5 ext_train.py  # E2 with p = 1
experiments/run_ext_jobs.sh experiments/ext_train_jobs4_persist_labelfree.txt 3 ext_train.py  # label-free persistence filter
python experiments/ext_prune.py --seeds 0          # E3, one process per seed (defaults = reported grid)
python analysis/ext_analysis.py && python analysis/build_ext_report.py
python analysis/make_html_deck.py          # slides/subset_selection_deck.html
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
  charged only to model-dependent policies) + measured greedy time (wall-clock based, so update counts can shift
  slightly with machine load). No communication cost by default.
* **Superseded results:** an early run of the random / stratified-random rows wrongly charged them a forward pass.
  Those rows were rerun; the old ones are kept in `results/taskB/aligned_superseded.jsonl`. The first version of
  the E2 persistence filter used the true background colour (a group label); it was replaced by a label-free rule
  and rerun, and the old rows are in `results/ext/train_superseded.jsonl`.

## 8. Limitations

Toy dataset with a very easy shortcut; 2–3 seeds; small validation minority groups (noisy model selection);
compute-only timing; everything depends on SPARE recovering the groups cleanly (minority recall of the inferred
clusters at corr 0.95, 3 seeds: 96.8% with a 1-epoch warm-up, 62.9% with 2 epochs, 21.7% with 5).
