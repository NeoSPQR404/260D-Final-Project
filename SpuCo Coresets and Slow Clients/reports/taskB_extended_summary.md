---
title: "Client-Fair Is Not Group-Robust: Spurious Correlations in Asynchronous Federated Learning"
subtitle: "CS 260D final project — extended summary (Task B: + slow-client coresets) · Team: [team member names] · preliminary results from our reimplementation"
---

*If the minority groups that break a spurious correlation live on slow devices, asynchronous federated learning (FL) can erase them. We combine federated group inference with group- and rate-aware aggregation to keep worst-group accuracy (WGA) without group labels — and test a fourth, cause-level fix: give the slow devices less work so they report as often as everyone else, without letting data selection throw away the minority examples they hold.*

# 1. Idea and motivation

**Problem.** Group-robust methods (GroupDRO, JTT, SPARE) assume one server sees all data. In asynchronous FL, fast devices report more often; if the rare examples that break a spurious correlation (a digit on an unusual background colour) sit on slow devices, the server trains on an even more correlated distribution. Existing async-FL fixes rebalance clients, not groups.

**Idea.** (1) *Diagnostic:* the effective spurious correlation the server sees, ρ_eff = 1 − Σ_k u_k m_k / Σ_k u_k n_k, where client k sent u_k updates and holds n_k examples, m_k of them in minority groups. (2) *Federated SPARE:* infer groups without labels by per-class k-means on the global model's early outputs across clients; the server sees only per-centroid sums and counts (secure-aggregatable); examples are upsampled by 1/|cluster|. (3) *Group- and rate-aware aggregation:* weight each update by the client's reweighted-data mass and undo its update rate, by scaling with 1/rate or by caching every client's latest model (as in ACE). **(4) New: speed up slow clients with group-constrained coresets.** Instead of re-weighting stale updates after the fact, attack the cause: a slow client trains each round on a weighted subset of a fraction p = 1/slow-factor of its data, so its rounds take as long as a fast client's. Each slow client assigns its examples to the *global* federated-SPARE centroids (already broadcast) and selects under a partition matroid over (class, inferred cluster), with facility location inside each cell (GC-FL) or random points inside each cell (stratified random); weights are CRAIG cluster sizes × SPARE upsampling. No group labels or raw data leave the client. Because a subset can also drop minority mass, we extend the diagnostic to a **weighted ρ_eff** = 1 − Σ_k u_k m^w_k / Σ_k u_k n^w_k, where m^w_k, n^w_k are the minority and total *weighted* mass of the data client k actually trained on: a subset raises u_k but may lower m^w_k.

**Framing.** The group-weighted cache already brings WGA close to centralized SPARE, so a coreset cannot be judged on WGA alone. The question is whether it reaches the **same WGA with less wall-clock time or client compute**, and whether it combines with the cache. Selection is not free: its cost (a forward pass over local data for model-dependent policies, plus the greedy) is charged to the slow client's clock.

# 2. Related work

*Centralized group robustness:* GroupDRO needs group labels; JTT and SPARE (Yang et al., 2024) infer groups from an early model but need all data in one place. *Spurious correlations in FL (all synchronous):* FedBEAL (CVPR'23) learns debiasing augmentations; Wang et al. (TMLR'24) target personalized models; FedDiverse ('25) selects diverse clients; FedSRCVaR ('24) minimizes a worst-case loss tail. None clusters groups across clients or studies asynchrony. *Participation imbalance:* FedStaleWeight ('24), FedAU (ICLR'24), MIFA (NeurIPS'21), CA2FL (ICLR'24) and ACE ('25) make each client count fairly, but report average or per-client accuracy, never WGA. *Coresets and stragglers (new):* CRAIG (Mirzasoleiman et al., ICML'20) selects weighted medoids whose gradient sum approximates the full gradient; EPIC (Yang et al., ICML'22) drops isolated gradients as likely poisons; FedCore (Guo et al., arXiv 2402.00219, 2024) builds per-client coresets by k-medoids so that stragglers finish on time and reports large training-time reductions at unchanged accuracy, and gradient-coreset selection has also been proposed for FL (arXiv 2401.06989). FedProx-style partial work (fewer local steps) is the classic straggler baseline. To our knowledge (from their abstracts), none of these evaluates worst-group accuracy or spurious correlations. Our centralized study (Task A) shows that weighted coresets keep the minority's *mass* at its full-data share while EPIC-style filters delete minority examples. **Gap:** does client-level fairness give group robustness; how can groups be inferred across clients without labels; and does reducing a slow client's work restore its minority groups' influence without data selection erasing them?

# 3. Preliminary experiments

**Setup (our reimplementation).** Real SpuCoMNIST (5 digit-pair classes × 5 background colours = 25 groups), LeNet, 10 clients; all minority-group examples on clients 0–1, majority examples split evenly; slow clients run 5× slower; correlation 0.95; test accuracy at the best validation-WGA checkpoint (ties go to the latest checkpoint). We re-implemented the teammate's protocol from his code: one local epoch of SGD (lr 0.05, no momentum, wd 10⁻², batch 32); FedAsync mixing a = min(0.9, 0.5·λ_k/sqrt(1+staleness)) with λ_k the client's federated-SPARE mass over its mean; federated SPARE at time 3; horizon 100 time units (one unit = one fast local epoch, ±5% jitter); evaluation every 5 units. Slow-client subsets use p = 0.2 and are reselected every 5 of the client's rounds with the current global model; selection cost is charged to the client's clock (compute-only timing, no communication cost). Seeds: 2 per row. *Why corr 0.95 here but 0.99 in Task A:* FL makes much less progress per unit of compute than centralized training; in a first feasibility round at 0.99 (shorter horizon, our original optimizer settings) every async run, including the slow=majority control, stayed near 0 WGA, as the teammate also observed at 0.995.

Our reimplementation (simulator v2, teammate protocol); corr 0.95; 10 clients; all minority data on clients 0–1; slow clients 5× slower; time unit = one fast local epoch; horizon 100; test metrics at the best-validation-WGA checkpoint (ties go to the latest checkpoint).

| Training | Slow clients | seeds | WGA (%) | Minority acc. (%) | ρ_eff (raw) | ρ_eff (weighted) | u_k slow / fast | Test WGA at t=50 (%) | Time to best val WGA | Selection time (units) |
|---|---|---|---|---|---|---|---|---|---|---|
| Async + fed. SPARE | majority | 2 | 90.4 ± 1.4 | 95.6 ± 0.2 | 0.941 | 0.941 | 19 / 97 | 88.4 ± 2.5 | 100 ± 0 | 0.0 |
| Async + fed. SPARE | minority | 2 | 1.4 ± 0.2 | 47.8 ± 1.5 | 0.988 | 0.988 | 19 / 97 | 0.0 ± 0.0 | 100 ± 0 | 0.0 |
| +1/rate scaling | minority | 2 | 63.0 ± 4.6 | 88.2 ± 1.1 | 0.988 | 0.988 | 19 / 97 | 38.9 ± 1.3 | 82 ± 25 | 0.0 |
| +group-weighted cache | minority | 2 | 85.7 ± 4.8 | 94.4 ± 0.3 | 0.988 | 0.988 | 19 / 97 | 60.1 ± 0.4 | 72 ± 11 | 0.0 |
| +random subset (slow) | minority | 2 | 83.9 ± 4.0 | 93.4 ± 0.5 | 0.952 | 0.952 | 93 / 97 | 31.7 ± 44.9 | 88 ± 11 | 0.0 |
| +EPIC subset (slow) | minority | 2 | 61.7 ± 7.3 | 83.3 ± 1.6 | 0.965 | 0.974 | 62 / 97 | 0.0 ± 0.0 | 90 ± 14 | 62.0 |
| +GC-FL coreset (slow) | minority | 2 | 79.6 ± 0.1 | 92.3 ± 0.3 | 0.963 | 0.963 | 67 / 97 | 0.0 ± 0.0 | 95 ± 0 | 51.7 |
| +strat. random (slow) | minority | 2 | 85.9 ± 4.3 | 94.5 ± 0.8 | 0.952 | 0.952 | 93 / 97 | 36.0 ± 50.9 | 90 ± 7 | 0.1 |
| +fewer local steps (slow) | minority | 2 | 85.2 ± 4.0 | 93.7 ± 0.7 | 0.952 | 0.952 | 93 / 97 | 54.6 ± 16.3 | 85 ± 0 | 0.0 |
| +GC-FL coreset (slow), scaled | minority | 2 | 42.8 ± 60.5 | 57.0 ± 51.8 | 0.962 | 0.962 | 68 / 97 | 1.9 ± 2.6 | 80 ± 28 | 50.6 |
| +strat. random (slow), scaled | minority | 2 | 87.1 ± 0.5 | 93.7 ± 0.9 | 0.952 | 0.952 | 93 / 97 | 43.9 ± 62.0 | 78 ± 4 | 0.1 |
| +fewer local steps (slow), scaled | minority | 2 | 89.5 ± 0.5 | 95.5 ± 0.1 | 0.952 | 0.952 | 93 / 97 | 72.0 ± 5.0 | 75 ± 14 | 0.0 |
| +GC-FL coreset + cache | minority | 2 | 85.4 ± 1.1 | 93.4 ± 0.5 | 0.963 | 0.963 | 67 / 97 | 53.4 ± 6.6 | 92 ± 4 | 52.2 |
| +strat. random + cache | minority | 2 | 81.7 ± 0.2 | 92.6 ± 0.7 | 0.952 | 0.952 | 93 / 97 | 21.6 ± 30.6 | 88 ± 4 | 0.1 |


*Reference (centralized, same data):* ERM 76.6 ± 6.7 and SPARE 89.4 ± 0.7 WGA (lr 10⁻², 20 epochs). The teammate reported, at 0.95 with his code: async + federated SPARE 88.9 ± 1.8 (slow = majority) and 10.3 ± 13.4 (slow = minority), 74.5 ± 0.6 with 1/rate scaling and 87.7 ± 0.7 with the group-weighted cache.

![Test WGA over simulated time (mean of 2 seeds, no model selection; WGA is a minimum over 25 groups, so single checkpoints are noisy).](../figures/taskB/wga_vs_time.png){width=92%}

Gradient alignment on slow clients, averaged over their rounds. The full gradient is the SPARE-weighted loss over all local data at the downloaded model.

| Slow-client policy | seeds | cos(sample grad, full grad) | ‖sample grad − full grad‖/‖full grad‖ | cos(update dir, full grad) | ‖unit update − unit full grad‖ |
|---|---|---|---|---|---|
| +GC-FL coreset (slow) | 1 | 0.962 | 0.250 | 0.341 | 1.136 |
| +EPIC subset (slow) | 1 | 0.729 | 0.672 | 0.308 | 1.158 |
| +fewer local steps (slow) | 1 | 0.952 | 0.291 | 0.342 | 1.136 |
| +random subset (slow) | 1 | 0.746 | 0.652 | 0.244 | 1.216 |
| +strat. random (slow) | 1 | 0.934 | 0.334 | 0.342 | 1.137 |


**Findings.**

1. **Reproduced: asynchrony erases slow-device minorities.** With federated SPARE, WGA is 90.4 ± 1.4 when the slow clients hold only majority data and 1.4 ± 0.2 when they hold the minority data, as ρ_eff rises from 0.941 to 0.988 (the teammate's ρ_eff values exactly). The group-weighted cache recovers 85.7 ± 4.8 (teammate: 87.7 ± 0.7) and 1/rate scaling 63.0 ± 4.6 (teammate: 74.5 ± 0.6; our reimplementation is lower).
2. **Giving slow clients less work fixes the cause.** Every policy that makes a slow client's round 5× cheaper raises its updates from 19 to 62–93 (fast clients: 97), lowers ρ_eff from 0.988 to 0.952–0.965, and restores most of the WGA with plain FedAsync aggregation and no server-side correction. The best variant, fewer local steps with the loss scaled by n_k/m, reaches 89.5 ± 0.5 WGA, on par with the slow=majority control and with the cache (85.7 ± 4.8), and gets there sooner in this snapshot (test WGA at t = 50, no model selection: 72.0 ± 5.0 vs 60.1 ± 0.4 for the cache).
3. **Selection can hurt: EPIC throws away the minority mass.** The EPIC-style subset is clearly worse (61.7 ± 7.3 vs 79.6 ± 0.1 for GC-FL). Its *weighted* ρ_eff (0.974) exceeds its raw ρ_eff (0.965), i.e. it removes minority mass on the client, and its sampled gradient is the least aligned with the client's full SPARE-weighted gradient (cosine 0.729 vs 0.962 for GC-FL, seed 0).
4. **The trivial baseline wins; facility location does not pay for itself here.** GC-FL (79.6 ± 0.1) does not beat fewer local steps (85.2 ± 4.0 unscaled, 89.5 ± 0.5 scaled) on WGA or time. GC-FL approximates the full gradient best (cosine 0.962, vs 0.952 for fewer steps, 0.934 for stratified random and 0.746 for a static random subset), but its forward pass at each reselection costs the slow clients 52 time units, so they send only 67 updates instead of 93. The per-cluster budget *without* facility location (stratified random, no forward pass) matches fewer steps (85.9 ± 4.3; 87.1 ± 0.5 scaled). CRAIG-style loss scaling (an effective 5× step on 20% of the data) is unstable for GC-FL: one of two seeds collapsed (42.8 ± 60.5).
5. **Coreset + cache does not add up.** GC-FL + cache gives 85.4 ± 1.1, about the cache alone (85.7 ± 4.8) but with lower seed variance; stratified random + cache gives 81.7 ± 0.2.

*Bottom line (preliminary, 2 seeds):* the coreset idea's mechanism is confirmed (cutting slow clients' work restores their update rate and the minority's influence, and it reaches the cache's WGA sooner), but the *group-constrained* coreset is not needed for it in this setting: cheap partial work on the full local data, or a stratified random subset, does as well or better, and an EPIC-style subset does clearly worse.

**Limitations.** (i) *Toy data:* SpuCoMNIST with a colour shortcut and a concentrated split (all minority data on two clients) is the easiest case for group inference (SPARE purity is perfect here) and the hardest case for asynchrony. (ii) *Compute-only timing:* the clock counts local training and selection compute; communication (a model upload per round) is ignored by default, which favours policies that send more, smaller updates (subsets, fewer steps). The simulator has a `--comm` flag for this ablation. (iii) *Dependence on SPARE cluster purity:* the per-cluster budget protects the inferred cells; with impure clusters it would protect the wrong ones (Task A shows recall dropping from 100% to 24% as the warm-up grows). (iv) *Selection overhead:* model-dependent policies pay a forward pass over all local data at each reselection; this costs the slow clients a sizeable share of their rounds (see the selection-time column) and is the main reason they report less often than the fewer-local-steps baseline. (v) 2 seeds per row; validation minority groups have ≈ 30 examples, so model selection is noisy.

# 4. Planned experiments (before the Dec 11 report)

1. **Does weighted ρ_eff predict WGA?** Sweep subset fraction p over {0.1, 0.2, 0.5, 1.0} × slow factor over {2, 5, 10} and correlation 0.9–0.995; plot WGA vs weighted ρ_eff across all runs.
2. **Cost of selection:** reselection every 1 / 5 / 20 rounds vs a static subset; cheaper features (reuse the SPARE-time outputs); the `--comm` ablation (round time = communication + compute).
3. **Baselines:** FedBuff, FedStaleWeight, FedAU; a FedSRCVaR-style CVaR loss; GroupDRO with true labels (upper bound); the oracle group-constrained subset with true groups. Placements: Dirichlet group splits (α = 0.1, 1); 50 clients, 20% participation. Hogwild limit; privacy of cluster counts. 3 seeds for everything.

**Contributions (template).** [Teammate] designed the async-FL problem, the ρ_eff diagnostic, federated SPARE and the rate/cache aggregation, and ran the original experiments. [Name 2] reimplemented the event-driven simulator. [Name 3] added slow-client coresets, selection-cost accounting and weighted ρ_eff. [Name 4] ran the experiments and analysis. [Name 5] wrote the report. All members discussed the results.

*Assumptions we made (documented):* all subset weights are used as sampling probabilities (with the CRAIG-style loss scaling n_k/m as an ablation); a slow client's round on m samples costs m/n_k of its full-epoch time; a forward pass costs 1/3 of a training step per example; random and stratified-random subsets are charged only their selection wall time because they reuse the cluster ids fixed at SPARE time; the cache weights each client's latest model by n_k·λ_k (as in the teammate's code). All numbers come from `results/taskB/aligned.jsonl` via `analysis/make_tables.py` and `analysis/build_reports.py`; an earlier run of the random and stratified-random rows that wrongly charged them a forward pass is kept in `results/taskB/aligned_superseded.jsonl`.
