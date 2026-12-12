# SpuCo Federated Learning (Method 1)

Spurious correlations under federated and asynchronous training, on SpuCoMNIST. We run SPARE's group inference
*federatedly* (federated Lloyd iterations over per-centroid sums and counts) and show that asynchrony, not federation,
is what breaks group robustness: when the clients that hold the minority groups are slow, the server trains on a more
correlated stream of updates. A server cache weighted by each client's group mass fixes this up to 5× slowness, and a
weighted effective correlation ρ^w_eff predicts worst-group accuracy (WGA) across aggregators.

**Final report:** [`report/CS260D_final_report.pdf`](report/CS260D_final_report.pdf). It covers all three methods of the
project; Method 1 is §3.1, §4.1 and Appendix A.

## What is in this folder

| Path | What it is |
|---|---|
| [`report/`](report) | Final report (NeurIPS 2025 style): PDF, LaTeX source `main.tex`, `refs.bib`, `neurips_2025.sty`, vector figures in `figs/` |
| [`final_experiments/`](final_experiments) | The final 260 runs: a third seed for the presented results, and 3 seeds for the correlation × slowness sweep, baselines, true-group upper bounds, placement, Hogwild and differential-privacy ablations. Code, every result as JSON, tables and figures |
| [`spuco_fl/`](spuco_fl) | The library everything builds on (`fl_spuco.py`: data, LeNet, SPARE, federated SPARE, FedAvg, async FL), plus the preliminary runs behind the one-page summary and the presentation. `results/fl/` holds seeds 0–1 of the main table |
| `spuco_fl_experiments.ipynb`, `spuco_data.py` | Self-contained replication notebook and data builder for the one-page summary (instructions further down, unchanged) |
| [`notebook_build/`](notebook_build) | Scripts that generate the notebook (`build_notebook.py`) and check that it gives bit-identical results to `spuco_fl/fl_spuco.py` (`check_equivalence.py`); `_colours_block.py` holds the stored colour draw that `spuco_data.py` embeds. Run them from inside the folder |
| `SpuCo Federated Learning Findings.docx` | Written findings |

`final_experiments/fl_ext.py` imports `../spuco_fl/fl_spuco.py` and reads data from `../data/cache/`, so keep the
folders side by side.

## Final experiments

### Reproduce

Install as in §1 below (also `pip install scipy` for `analysis.py`), then from this folder:

```bash
python spuco_data.py --root data            # MNIST + our exact SpuCoMNIST draws for correlation 0.95 and 0.995
cd final_experiments
python build_data.py 0.9 0.965              # seeded spuco draws (data seed 0) for the other two correlations
python run_queue.py 0 --smoke --only A/async_fedspare_ace_minslow/s2   # optional: one ~1-minute run with a tiny horizon to
                                            # check the setup (results in smoke/, numbers meaningless)
bash launch.sh 105                          # two single-thread workers; each stops starting new jobs after 105 minutes
```

`jobs.py` defines the 260 jobs. Each finished job writes `results/<id>.json` and is skipped on the next launch, so
re-run `launch.sh` until every job is done; creating a file named `STOP` makes the workers finish their current job and
exit. One run takes 3.5–16 minutes on one CPU core, about 42 CPU-hours in total.

Then:

```bash
python summary.py            # markdown tables per block, mean ± sample sd over seeds (output saved as final_tables.md)
python analysis.py           # Spearman correlation of WGA with ρ_eff and ρ^w_eff over the asynchronous runs
python figures.py            # quick-look PNGs -> figs/
python paper_figs.py         # report figures -> ../report/figs/*.pdf
cd ../report && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

### Job blocks

| Block | Runs | Content |
|---|---|---|
| A | 14 | Third seed (seed 2) for every row of the presented results: ρ = 0.95, minority data on clients 0–1, slow factor 5 |
| B | 114 | Sweep over ρ ∈ {0.9, 0.95, 0.965, 0.995} × slow factor ∈ {1, 2, 5, 10} (ρ = 0.995 at 1× and 5× only) for federated SPARE, + 1/rate and + group cache |
| C | 45 | Baselines, with federated SPARE weights and with ERM: FedBuff (plus a no-slow control), FedStaleWeight, ACE (uniform cache), size-only cache, CVaR loss, and FedAvg / FedAU when the minority clients join 20% of rounds |
| D | 24 | True group labels: true-group balanced weights in async (plain, + 1/rate, + cache), FedAvg and central training; central GroupDRO; central ρ = 0.995 with inferred vs. true groups |
| E | 45 | Placement: Dirichlet group splits (α = 0.1, 1) and 50 clients with 20% participation |
| F | 18 | Hogwild limit (one SGD step per update) and Gaussian noise on the federated-SPARE aggregates (σ = 10, 50, 200) |

### Where each number in the report comes from

| Report | Source |
|---|---|
| Table 1 | Block A (seed 2) and `spuco_fl/results/fl/` (seeds 0–1) |
| Table 2 | FedAsync / + 1/rate / + group cache rows: block B (ρ = 0.95, 5×); every other row: block C |
| Table 3 | Blocks D, E and F |
| Figure 1, Table 8 | Block B (`summary.py B`; last-checkpoint WGA is the `final` field) |
| Figure 2, Spearman values | `analysis.py`: the 171 asynchronous runs with concentrated placement (blocks A–D, F) |
| Figure 3 | The `selected` (best validation WGA) and `final` (last checkpoint) fields of the runs |

Every result JSON holds the full evaluation history (`hist`), the selected and final checkpoints, per-client update
counts, n_k, m_k, λ_k, ω_k, M_k, ρ_eff (`eff_spurious_corr`) and ρ^w_eff (`rho_eff_w`).

**Seeding.** All runs in `final_experiments/` call `spuco.utils.set_seed` before building the model, so they are
reproducible. Seeds 0–1 of Table 1 (`spuco_fl/results/fl/`) were run before we found the spuco reseeding pitfall
(§5 below) and used unseeded initial weights.

---

## Replication package for the one-page summary: "Client-Fair Is Not Group-Robust"

This package contains everything needed to rerun every experiment behind our one-page project summary: the data, the
code and the expected numbers. The project studies spurious correlations under federated and asynchronous training,
on SpuCoMNIST.

| File | What it is |
|---|---|
| `spuco_fl_experiments.ipynb` | All code, with the formulas behind each computation: SPARE, federated SPARE, FedAvg, async FL, effective correlation, the three experiments, results and figures |
| `spuco_data.py` | Data: downloads MNIST (mirrors + MD5 check), builds SpuCoMNIST, and rebuilds our exact dataset draw |
| `README.md` | These instructions |

### 1. Install

You need Python 3.10 or newer, about 4 GB of RAM and 1.2 GB of disk. A CPU is enough; no GPU is needed.

```bash
pip install torch torchvision                 # CPU-only build: add  --index-url https://download.pytorch.org/whl/cpu
pip install spuco==2.0.3 scikit-learn matplotlib numpy jupyter
```

`spuco` pulls in heavy dependencies (transformers, wilds, umap-learn, grad-cam). The code only uses its SpuCoMNIST and
LeNet parts.

**Versions we used:**

| Package | Version |
|---|---|
| Python | 3.13.18 |
| torch | 2.15.0 |
| torchvision | 0.29.2 |
| spuco | 2.0.3 |
| scikit-learn | 1.9.1 |
| numpy | 2.5.3 |
| matplotlib | 3.11.2 |

### 2. Get the data (about 2 minutes)

```bash
python spuco_data.py --root data
```

This does three things:
1. Downloads the 4 MNIST files (11 MB) into `data/MNIST/raw/`. It tries torchvision's S3 mirror, then a GitHub copy,
   then yann.lecun.com, and checks each file against the official MD5.
2. Builds SpuCoMNIST (LARGE colour patch) for correlations 0.995 and 0.95.
3. Caches each split as a tensor file in `data/cache/` (1.1 GB in total).

If every mirror fails, download the four `*-ubyte.gz` files by hand, put them in `data/MNIST/raw/`, and run the
command again.

**Which colours you get (`--colours`):**
- **`ours` (default):** the exact dataset draw our numbers come from.
  - Every image's background colour is stored inside `spuco_data.py` (13 KB) and painted onto the MNIST digits the
    way spuco does it.
  - We checked that the result is bit-for-bit identical to the data we trained on.
  - This mode covers only correlations 0.995 and 0.95.
- **`seeded`:** a fresh draw by the spuco library with a fixed seed, for any other setting, for example
  `python spuco_data.py --root data --colours seeded --strengths 0.9 0.965`.

> Why the colours are shipped: when `spuco.utils.set_seed` has not been called, spuco picks a random seed every time it
> builds SpuCoMNIST. Two unseeded builds therefore assign different background colours: about 10% of training images
> and 80% of test images differ. Our experiments used one unseeded build.

### 3. Run the notebook

```bash
jupyter lab spuco_fl_experiments.ipynb       # then Run All
```

Set the configuration cell at the top first.

| Setting | Meaning |
|---|---|
| `MODE = "quick"` | Every code path with tiny budgets: about 8 minutes on 2 CPU cores with the defaults, about 15 with all experiments switched on. **Its numbers are meaningless**; it only checks that everything runs. |
| `MODE = "full"` | The settings behind our numbers |
| `RUN_A`, `RUN_C` | The two experiments in the summary (on by default) |
| `RUN_A_LIBRARY` | Optional cross-check with spuco's own training classes (slow) |
| `RUN_B` | Optional learning-rate check |
| `THREADS` | Torch CPU threads. Our runs used 1 thread per process; use 1 for the closest match |
| `WORKER`, `N_WORKERS` | Split Experiment C across several copies of the notebook (see below) |

**Full-mode run times on one CPU core:**

| Part | Jobs | Time |
|---|---|---|
| Experiment A (99.5% correlation) | ERM 3 seeds × about 4 min; SPARE 3 seeds × 8–10 min | about 40 min |
| Experiment C (95% correlation) | 14 jobs × 2 seeds, 4–11 min each | about 4 hours |

To split Experiment C:
1. Make two copies of the notebook. Set `WORKER = 0` in one and `WORKER = 1` in the other, and `N_WORKERS = 2` in
   both. Run them at the same time.
2. Then run the Results section in either copy. Both copies write to the same `results/` folder.

Every run is saved as one JSON file and skipped if that file already exists, so you can stop and resume at any time.

To run without the Jupyter interface:
```bash
jupyter nbconvert --to notebook --execute spuco_fl_experiments.ipynb --output executed.ipynb \
    --ExecutePreprocessor.timeout=-1
```

### 4. What you should get (full mode, `COLOURS = "ours"`)

Accuracies are on the balanced test split, in %. Checkpoints are chosen by validation worst-group accuracy (WGA).

**Experiment A: SpuCo reproduction, correlation 0.995, centralized, 3 seeds**

| Method | Paper WGA | Paper avg | Ours WGA | Ours avg |
|---|---|---|---|---|
| ERM | 0.0 ± 0.0 | 99.5 ± 0.0 | 0.0 ± 0.0 | 99.5 ± 0.0 |
| SPARE | 78.6 ± 4.6 | 97.2 ± 0.6 | 70.4 ± 2.6 | 98.0 ± 0.6 |

**Experiment C: correlation 0.95, 10 clients, all minority-group data on clients 0–1, slow clients 5× slower, 2 seeds**

| Training | Slow clients | WGA | Minority acc. | ρ_eff |
|---|---|---|---|---|
| Central ERM | — | 6.3 ± 0.6 | 52.3 ± 2.7 | — |
| Central SPARE | — | 89.9 ± 2.1 | 95.8 ± 0.3 | — |
| FedAvg + client-local SPARE | none | 0.9 ± 1.2 | 40.2 ± 7.3 | — |
| FedAvg + federated SPARE | none | 89.5 ± 0.9 | 94.9 ± 0.2 | — |
| Async ERM + rate correction (client-fair) | minority | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.988 |
| Async + federated SPARE | majority | 88.9 ± 1.8 | 94.7 ± 0.7 | 0.941 |
| Async + federated SPARE | minority | 10.3 ± 13.4 | 46.4 ± 22.1 | 0.988 |
| Ours: + 1/rate scaling | minority | 74.5 ± 0.6 | 89.9 ± 0.6 | 0.988 |
| Ours: + group-weighted cache | minority | 87.7 ± 0.7 | 94.0 ± 0.9 | 0.988 |

The notebook prints your numbers next to these. Expect agreement **within the seed-to-seed spread**, not digit for
digit, for two reasons:
- Our runs had unseeded model initialization (see the spuco seeding pitfall in §5).
- A different machine or thread count changes the order of floating-point sums.

The minority-slow baseline (10.3 ± 13.4) is the noisiest row.

What *is* exact:
- The data, when `COLOURS = "ours"`.
- The code: the notebook's functions give bit-identical results to the code that produced our numbers when started
  from the same initial model.
- Repeated runs of this notebook with the same seed, torch version and thread count give identical results.

### 5. Decisions and pitfalls you may hit

- **matplotlib ≥ 3.9 breaks spuco 2.0.3** (`matplotlib.cm.get_cmap` was removed). Both files restore it before
  importing spuco.
- **SPARE learning rate.** The paper lists lr = 0.01 for this setting, but it collapses training to a single class
  (20% balanced accuracy), both in spuco's own `SpareTrain` and in our code. We use 0.001, the value in the authors'
  quickstart notebook, with 50 epochs (the best epoch comes after epoch 30).
- **spuco reseeds torch with its own seed.** `spuco.models.model_factory` (and SpuCoMNIST) call spuco's
  `seed_randomness`. That uses a *random* seed unless `spuco.utils.set_seed` was called, so `torch.manual_seed` alone
  does not fix the initial weights or the colour draw. The notebook calls `set_seed(seed)` in `new_model`, and
  `spuco_data.py` ships our colours or seeds the build.
- **Parameter vectors are copied.** `torch.nn.utils.vector_to_parameters` makes parameters *views* of the vector, so
  local training would overwrite the FedAvg global model. `set_vec` copies first; the notebook checks this in §3.
- **Why 0.95 for the federated runs.** At 0.995 there are about 10 training images per minority group, and correct
  FedAvg makes much less progress per round than a centralized epoch, so WGA stays near 0 within budget. The 0.995
  setting is used only to reproduce the paper (Experiment A).
- **Model selection.**
  - The server holds a validation split with group labels (standard in group-robustness work).
  - Federated runs report the checkpoint with the best validation WGA; ties go to the latest checkpoint.
  - Centralized runs use the first maximum, as spuco does.
- **Seeds.** The summary uses 2 seeds for Experiment C. Add `2` to `FL_SEEDS` for a third.

### 6. Where each claim of the summary comes from

| Summary claim | Notebook |
|---|---|
| Sanity check against the SpuCo paper | §7, Experiment A |
| Federated vs client-local SPARE | §9–10, Experiment C rows `fedavg_*` |
| Slow minority clients erase group robustness; ρ_eff 0.95 → 0.988 | §11, rows `async_fedspare_{maj,min}slow`, Figure 2 |
| Client-fair correction alone fails; ours recovers 74.5 / 87.7 | §11, rows `async_erm_rate_minslow`, `async_fedspare_{rate,ace}_minslow`, Figure 1 |
| lr 0.05 for FedAvg | §12, Experiment B |
