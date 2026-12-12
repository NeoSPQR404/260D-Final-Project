# Internal review of Method 3 (before writing the final paper)

Reviewer stance: critical conference reviewer. Every number quoted here was read from `results/**/*.jsonl` on Dec 11.

## Summary of the submission
Group-blind data selection (CRAIG, EPIC, EL2N) under a spurious correlation on SpuCoMNIST; a partition-matroid
quota over label-free SPARE clusters; stress tests of the group inference it depends on (warm-up timing, SPARE's
power rule, label noise); transfer to slow clients in asynchronous FL; and a short pruning bridge.

## Strengths
1. A clean, measurable decomposition (coverage = distinct minority examples kept, mass = minority share of the
   training weight) that explains *why* each group-blind method fails, before any training.
2. Strong, consistent headline: at corr 0.99 / 5%, the stratified quota gets 72.2 ± 3.2 WGA (5 seeds) vs 68.2 ± 4.9 for
   full-data SPARE and 0.3 for Random+SPARE, with identical minority mass (~80%) in the last two.
3. New ablations separate the ingredients: quota with *uniform* weights already reaches 66.5 ± 0.7 (selection alone
   debiases), and GC-FL's gap to stratified random disappears with cell-uniform weights (71.2 ± 4.1): the medoid
   weights, not the medoid choice, were the problem.
4. Honest negative results (noise filters fail out of distribution; coresets lose to "fewer local steps" in FL).

## Weaknesses
1. **Storyline.** The old reports are three parallel write-ups (Task A, Task B, E1–E3). The paper needs one thesis:
   *selection under SC is a coverage–mass problem; a quota over inferred groups solves it; therefore group inference
   becomes the bottleneck*, with E1/E2 as the stress test of that bottleneck, Task B as transfer to Method 1's setting
   and E3 as a bridge to Method 2. Task B's many policy variants and E3's full grid go to the appendix.
2. **Team hypothesis not tested directly.** "Subset selection improves WGA by filtering redundant majority examples"
   had no direct control. *Fixed:* added an unweighted random 5% subset and unweighted CRAIG at 0.99 (3 seeds each,
   `results/taskA/train_ctrl_s*.jsonl`): random filtering gives 0.0 WGA, unweighted CRAIG 18.5 (0.0–46.8). Only a
   group-aware quota supports the hypothesis.
3. **Post-hoc design.** `traj_persist`'s threshold was tuned on seeds 0–1 at 5% noise with noise labels visible;
   `spare_disagree` was designed after `traj_persist` failed. Required: label each E2 setting as tuning / held-out /
   post-hoc in the table. Only corr 0.97 / 3% is held out for `spare_disagree`, and there it *loses* to
   `traj_persist` (67.0 vs 74.8 full data; 50.3 vs 77.8 at 5%). The paper must not present `spare_disagree` as a fix.
4. **SPARE power rule confound.** E1/E2 fix p = 1 post hoc. The a-priori `|psnap` rule did not remove the
   instability (LeNet seed 2 ~50, TinyNet 0 on 2 seeds). State this as a finding (the power rule is fragile), not hide it.
5. **Seeds.** Headline rows have 5 seeds, most others 3, and some Task B variants 2. Wording must follow the spread
   (e.g. GC-FL > stratified random at 0.95 / 2% is a hint only).
6. **Model selection uses group-labelled validation data** in every row (shared with Method 1); report final-epoch or
   late-window WGA alongside.

## Correctness checks (code and data)
* `selection/methods.py`: group labels (`ctx["g"]`) are used only by `oracle_gcfl`; `allocate` water-fills correctly;
  `weight_mode` ablations do what they say. OK.
* `spare.py`: k by silhouette, p = 2 iff silhouette < 0.9 (spuco rule). Federated sizes come from the last Lloyd
  assignment (off by at most one iteration; negligible). OK.
* `experiments/ext_common.py`: `traj_persist`, `spare_disagree` and `minority_cluster_mask` use only observed labels,
  clusters and model outputs (no colour or group label). The superseded leaky filter is excluded. Cache keys
  include the noise draw (`_ns`) for trajectories and debiased models. The debiased-model key does not include the
  proxy architecture, but `spare_disagree` was only run with LeNet trajectories, so no collision happened.
* `fl/simulator.py` trajectory fed-SPARE: still only sums and counts leave a client. For small `spare_time` (t = 1),
  the early snapshots are taken before any update arrives, so they equal the initial model. This explains the low
  recall (0.28) at t = 1 for both feature types; it is a property of the clock, not a bug.
* **Bug found (analysis):** `results/taskA/train.jsonl` also holds 5-epoch warm-up rows at corr 0.95 / 2% (seeds 0–1
  duplicated). Naive grouping mixes them in (e.g. GC-FL 63.4 ± 29.4 instead of 82.3 ± 1.0). The generator filters on
  `warmup == 1` and keeps the 5-epoch rows only for the warm-up ablation.
* **Stale numbers:** README's Task B table (2 seeds) differs from the 3-seed results (e.g. no-fix 1.4 → 2.6; fewer
  steps 89.5 → 85.8). The final paper regenerates every number from results/; the README now points to it.
* `fedspare_timing.jsonl` runs stop after inference; their WGA fields are meaningless (0) and are not reported.

## Required changes (all done in the final paper)
1. One thesis and ordering: diagnostics → quota → ablations → inference stress tests → FL → pruning.
2. Direct test of the team hypothesis (added controls).
3. Status column (tuned / held-out / post-hoc) for every noise-filter setting; conclusion stated as negative.
4. Hypothesis-verdict table; limitations including group-labelled model selection, CPU-only, toy data.
5. Theory section limited to claims that are actually true: CRAIG mass identity (exact when Voronoi cells are
   group-pure), per-cell greedy keeps (1 − 1/e) because the objective is separable across cells.

## Decision
Accept as Method 3 after the changes above. The contribution is the diagnosis (coverage vs mass) and the
quota; the inference fixes are partial and must be presented as such.
