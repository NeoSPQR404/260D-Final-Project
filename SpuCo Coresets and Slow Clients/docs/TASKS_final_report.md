# Open tasks for the final report (due Dec 11)

For a teammate joining the data-selection part. Everything lives in `SpuCo Coresets and Slow Clients/`
(team repo). Read the README there first (setup in §5, reproduction commands in §6), then
`reports/extensions_summary.pdf` for the follow-up experiments these tasks build on.

**Ground rules (to avoid conflicts):**

* Work on your own branch, e.g. `git checkout -b <yourname>-tasks`; merge into `main` via a PR that only touches this folder.
* Write results to **your own** files: every script takes `--out`, e.g. `--out results/ext/train_<yourname>.jsonl`.
  Scripts skip rows that already exist in their output file, so you can stop and resume.
* Never type numbers into reports or slides by hand. Add them to the analysis scripts (`analysis/ext_analysis.py`,
  `analysis/make_tables.py`), which read the `.jsonl` files.
* CPU is enough. One training run takes about 5 min with 2 threads (`TORCH_THREADS=2`); run 4–5 in parallel.
* Main setting unless stated: SpuCoMNIST, correlation 0.95, LeNet, equal-step protocol, 3 seeds (0, 1, 2).

Tasks are in priority order. Tasks 1–3 close the most obvious gaps in the current results; 4–7 are useful but optional.

---

## Most valuable

### Task 1. Test the noise filter on settings it was not tuned on (about half a day of compute)

**Why.** Our label-noise filter (`traj_persist`: inside SPARE's minority clusters, drop examples whose colour-class
probability stays above 0.8 throughout epochs 2–5) had its threshold chosen on seeds 0–1 at 5% noise *with the noise
labels visible*. Reviewers will ask whether it only works where it was tuned.

**What.** Keep the filter exactly as it is (threshold 0.8 and window (2, 5] are hard-coded in
`experiments/ext_common.py → noise_filter`; do not change them) and run it on unseen settings:

* noise 2% and 10% at corr 0.95;
* noise 1% at corr 0.99;
* new seeds 3 and 4 at the original setting (corr 0.95, noise 5%).

```bash
python experiments/ext_train.py --corr 0.95 --eta 0.10 --seeds 0 1 2 --budgets 1.0 --methods full_spare \
    --filters none oracle traj_persist --grouping "snap@1|p1" --tag e2heldout --out results/ext/train_<yourname>.jsonl
python experiments/ext_train.py --corr 0.95 --eta 0.10 --seeds 0 1 2 --budgets 0.05 --methods strat_random_equal \
    --filters none oracle traj_persist --grouping "snap@1|p1" --tag e2heldout --out results/ext/train_<yourname>.jsonl
# repeat for --eta 0.02 (corr 0.95), --corr 0.99 --eta 0.01, and --eta 0.05 --seeds 3 4
```

**Deliverable.** A table like `reports/tables/ext_e2_train_eta0.05_p1.md` for each new setting (add tag `e2heldout`
to the loop at the end of `train_tables()` in `analysis/ext_analysis.py`, and make it read your results file).
If the filter still beats "no filter" and stays close to "oracle", the result stands. If not, that is an honest
negative result for the report.

### Task 2. Choose SPARE's power without looking at the results (about half a day)

**Why.** SPARE upsamples cluster c by 1/|c|^p, with p = 2 when the class's silhouette score is below 0.9.
Trajectory features have lower silhouettes, so that rule switched some classes to p = 2 and made the results
unstable. We then fixed p = 1 for all runs (`"...|p1"` groupings). That choice was made *after* seeing the results,
so we need a version that does not depend on it.

**What.** Keep the trajectory clusters, but take p from the silhouette of the 1-epoch **snapshot** (whose scores are
on the scale the 0.9 threshold was designed for). In `experiments/ext_common.py → build_ctx`, add a `|psnap`
suffix next to the existing `|p` handling, roughly:

```python
if spec.endswith("|psnap"):
    spec = spec[: -len("|psnap")]
    cl = grouping(traj, y, spec, seed=seed, max_k=max_k)
    cl["power"] = grouping(traj, y, "snap@1", seed=seed, max_k=max_k)["power"]  # per-example power of its class
```

Then rerun E1 (2% budget):

```bash
for arch in lenet tiny; do for s in 0 1 2; do
  python experiments/ext_train.py --corr 0.95 --budgets 0.02 --methods gcfl_equal strat_random_equal \
      --grouping "traj@0-5|psnap" --arch $arch --seeds $s --tag e1 --out results/ext/train_<yourname>.jsonl
done; done
```

**Deliverable.** Two new rows in `reports/tables/ext_e1_train.md` (add the grouping labels to `GLAB` in
`analysis/ext_analysis.py`). **Heads-up:** on seed 2 the 1-epoch snapshot itself has one class just below 0.9, so
this may reproduce the instability. Either way it is a useful finding: it would show that SPARE's power rule, not the
trajectory, is the fragile part.

### Task 3. Carry the fixes into the other parts of the project (about 1 day)

This is what lets the final report say that all three parts (async FL, data selection, pruning) hinge on group
inference.

**3a. Trajectory grouping in federated SPARE.** In `fl/simulator.py`, `Sim.run_spare()` computes each client's
softmax outputs once, at simulated time `--spare_time` (default 3), and runs `federated_kmeans` on them.
`federated_kmeans` accepts any feature dimension and clients still only send per-centroid sums and counts, so a
trajectory version stays federated:

* store each client's softmax outputs at a few earlier times (e.g. t = 1, 2, 3) inside the main loop of `Sim.run()`;
* in `run_spare()`, concatenate them per example (divide by √(number of snapshots), as `grouping_features` does in
  `experiments/ext_common.py`) and pass that to `federated_kmeans`;
* add a flag such as `--spare_features snapshot|trajectory`.

Experiment: the hard setting (minority data on the slow clients), with `--spare_time` 1, 3, 5 and 8, snapshot
vs trajectory, seeds 0–2. The snapshot version should degrade as `spare_time` grows; the question is whether the
trajectory version does not.

```bash
python experiments/taskB_run.py --name "fedSPARE snapshot, t=5" --spare_time 5 --server cache --seed 0 --out ext_fl_<yourname>
```

(About 15 min per run. Also log `spare_info["purity"]`, which the simulator already computes.)

**3b. Group purity in the pruning runs.** Lavin's SPARE-style fine-tuning after pruning had very large variance
across seeds (WGA 19 → 59.5 on average). In our pruning experiment (E3) the same symptom on seed 2 came from impure
SPARE clusters. Ask Lavin for the per-seed cluster assignments (or rerun his inference) and compute minority recall
per seed with `purity_stats` in `experiments/ext_common.py`. If the bad seeds are the impure ones, that explains
his variance and links his part to ours.

---

## Useful but secondary

### Task 4. More seeds for the headline rows (compute only)

Bring every row that appears on the slides to 5 seeds (`--seeds 3 4`):

```bash
python experiments/central_refs.py --corr 0.99 --seeds 3 4 --warmup 1 --methods erm spare
python experiments/taskA_train.py --corr 0.99 --seeds 3 4 --budgets 0.05 \
    --methods random+spare craig+spare epic+spare strat_random_equal gcfl_equal oracle_gcfl
python experiments/taskA_train.py --corr 0.95 --seeds 3 4 --budgets 0.02 \
    --methods random+spare craig+spare strat_random_equal gcfl_equal oracle_gcfl
python experiments/ext_prune.py --seeds 3 --sparsities 0.8 0.9 0.95 --ft_epochs 1   # one process per seed
```

Plus the E1/E2 rows with `--seeds 3 4` (copy the lines from `experiments/ext_train_jobs2.txt` and `ext_train_jobs3.txt`).
Tables, reports and slides pick up the new seeds automatically when regenerated.

### Task 5. Budget × correlation sweep: when does the quota matter?

Budgets 1, 2, 5, 10, 30% × correlation 0.9, 0.95, 0.97, 0.99, 0.995, for `random+spare`, `strat_random_equal` and
`gcfl_equal`, plus full-data SPARE per correlation (`central_refs.py`). Build each new correlation's dataset first
(`python data.py 0.9`, about 15 s per split). Start with seeds 0–1: that is about 150 runs, roughly 4–5 h with 4 in
parallel.

Deliverable: two heatmaps (add a function to `analysis/make_figures.py`): WGA gain of the quota over random selection,
and of GC-FL over stratified random. Expected: the quota matters most at high correlation and small budgets; facility
location only matters where the budget is too small to keep every minority example.

### Task 6. Why does GC-FL lose to random picks inside the quota?

At 5% / corr 0.99, quota + facility location gets 58.8 WGA vs 70.8 for quota + random picks. Our guess: facility
location's medoid weights pile the majority mass onto a few typical images, so the model sees less variety. Test it
with a variant that keeps GC-FL's *selection* but uses stratified random's *weights* (each selected point in a cell
weighted |cell| / k_cell, times SPARE's factor). In `selection/methods.py`, add an option to
`group_constrained_fl` that replaces `gm` by `np.full(kk, len(pool) / kk)` when `within == "fl"`, register it as e.g.
`gcfl_equal_unifw`, and run it at corr 0.99 / 5% and corr 0.95 / 2% (3 seeds, `taskA_train.py`). If it closes the gap,
the weights were the problem.

### Task 7. Iterative magnitude pruning with rewinding (lecture 12)

`experiments/ext_prune.py` only does one-shot global pruning. Add IMP with rewinding: prune 20% of the remaining
weights per round, rewind the surviving weights to their values at epoch 1 (save that checkpoint during dense
training), retrain, and repeat until 90% sparsity. Then compare the same fine-tuning sets as E3 (none / all data /
random 5% / group-balanced 5% / all data + SPARE). This connects our "data for pruning" result to the lottery-ticket
material and to Dylan's and Lavin's pruning part.
