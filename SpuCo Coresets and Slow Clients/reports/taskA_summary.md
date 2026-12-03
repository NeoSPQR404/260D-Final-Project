---
title: "Coresets Keep the Minority, Not Its Weight: Data Selection under Spurious Correlations"
subtitle: "CS 260D final project — project summary (Task A) · Team: [team member names] · preliminary results"
---

*Under a spurious correlation, gradient coresets find the rare minority-group examples (they are isolated in gradient space) but weight them back down to their tiny share of the data, while robustness filters such as EPIC delete them outright; a per-cluster budget over SPARE-inferred groups keeps worst-group accuracy (WGA) close to full-data SPARE with 2–5% of the data.*

# 1. Idea and motivation

**Problem.** Data selection (coresets, pruning) is the standard way to train faster, and the course gives two rules for it. CRAIG keeps *medoids* (typical points) and weights each by the size of its cluster; EPIC *drops isolated points* in gradient space as likely poisons. Under a spurious correlation, the examples that break it (a digit on an unusual background colour) are exactly the rare, atypical points, and worst-group accuracy depends on them. Nobody reports WGA for these selection methods, so selection may be silently destroying group robustness.

**Idea.** (1) *Diagnose before training*: for every method, measure both **which** minority examples a subset keeps (counts) and **how much weight** they carry (the minority share of the subset's weighted mass). (2) *Fix*: select under a **partition matroid** over SPARE-inferred groups. Per class, cluster the early-epoch softmax outputs (no group labels); give every (class, cluster) cell its own budget (equal, proportional or square-root allocation); run greedy facility location inside each cell; weight each medoid by (points it represents) × SPARE's 1/|cluster| upsampling. We call this **GC-FL**; the same budget with random points inside each cell is the **stratified-random** baseline.

**What we expected and what we found.** We hypothesised (H1) that CRAIG under-selects minority examples or gives them tiny weights, (H2) that EPIC drops them, and (H3) that GC-FL fixes both. The diagnostics *falsified the count half of H1*: CRAIG keeps far **more** minority examples than random sampling, because they are isolated medoids, yet its weights give them back exactly their full-data share. H2 holds strongly. We therefore reframed the question as **mass vs. coverage**: weights decide how much the minority counts, and selection decides how many distinct minority examples carry that weight.

# 2. Related work

*Coresets for efficient training.* CRAIG (Mirzasoleiman et al., ICML'20) selects weighted medoids whose gradient sum approximates the full gradient (facility location, greedy); CREST (Yang et al., ICML'23) extends this to deep networks with mini-batch coresets. *Coresets for robust training.* CRUST (Mirzasoleiman et al., NeurIPS'20) selects medoids to be robust to noisy labels; EPIC (Yang et al., ICML'22) removes isolated points (clusters of size 1) to defend against data poisoning. *Score-based pruning.* EL2N/GraNd (Paul et al., NeurIPS'21) and forgetting events (Toneva et al., ICLR'19); Sorscher et al. (NeurIPS'22) show that with abundant data one should keep hard examples and with scarce data easy ones. *Group robustness.* GroupDRO (Sagawa et al., ICLR'20) needs group labels; JTT (Liu et al., ICML'21) and SPARE (Yang et al., AISTATS'24) infer groups from an early model; SPARE clusters early outputs per class and upsamples small clusters. *Pruning and bias (closest prior work).* Vysogorets et al. (DRoP, ICLR'25) show that pruning algorithms can produce class-biased classifiers and set per-*class* quotas from validation error, with random pruning inside each class. Dharmasiri et al. (arXiv 2507.11690, 2025) study coreset selection on ten spurious-correlation benchmarks and report that embedding-based scores carry a lower risk of amplifying bias than learning-dynamics scores, and that prioritising difficult samples lowers bias without reliably guaranteeing robustness (we have read only their abstract so far). **Gap:** prior work measures bias at the class level or for score-based policies; none separates *which* points from *how much weight* for weighted gradient coresets, none studies EPIC-style isolation filters under spurious correlations, and none imposes a per-*inferred-group* (label-free) constraint on facility location.

# 3. Preliminary experiments

**Setup.** SpuCoMNIST from the `spuco` package (5 digit-pair classes × 5 background colours = 25 groups; large colour patch), LeNet, SGD (lr 0.01, momentum 0.9, wd 5·10⁻⁴, batch 64). Selection features are the last-layer gradient proxy softmax(p) − onehot(y) from a short ERM warm-up on all data (2 epochs for the diagnostics, 1 epoch for training runs, where the inferred clusters are much purer, see below). Facility location is solved exactly with lazy greedy per class (and per cell for GC-FL). Training uses the subset's weights as sampling probabilities and the **equal-step protocol**: every subset gets the SGD steps of 20 full-data epochs (with only 20 *epochs*, a 5% subset gets one epoch of updates, and undertraining would hide the selection effect). We report test metrics at the best-validation-WGA checkpoint; group labels are used only for this model selection and for the diagnostics/oracle. *Correlation:* with our training recipe, full-data ERM is already fairly robust at 0.95 (WGA 76.6 ± 6.7), so training runs use 0.99, where ERM collapses (WGA 0.0 ± 0.0; its validation WGA is 0 at every epoch, so the selected checkpoint is the first one, and its final-epoch test WGA is 11.3 ± 4.2) and full-data SPARE recovers (69.3 ± 2.7). Ties in validation WGA go to the earliest checkpoint here (Task B uses the latest). The teammate's ERM reference at 0.95 (6.3 WGA) used lr 10⁻³; ours uses lr 10⁻², which is the main difference. Seeds: 3 for the diagnostics, 2–3 for training (see the seeds column; more are planned).

**Diagnostics at 5% and 10% budgets (corr 0.95; no training).** *Minority kept* is the fraction of all minority examples that the subset contains (random sampling keeps ≈ the budget); *minority mass* is the minority share of the subset's total weight.

Corr 0.95, 2-epoch warm-up, gradient features; minority base rate 5.0%.

| Method | Budget | seeds | Minority kept (%) | Minority share of subset (%) | Minority mass, CRAIG weights (%) | Minority mass, training weights (%) | Empty groups (/25) |
|---|---|---|---|---|---|---|---|
| Random | 5% | 3 | 5.3 ± 0.4 | 5.3 ± 0.4 | 5.3 ± 0.4 | 5.3 ± 0.4 | 0.3 ± 0.6 |
| Random | 10% | 3 | 9.9 ± 0.4 | 5.0 ± 0.2 | 5.0 ± 0.2 | 5.0 ± 0.2 | 0.0 ± 0.0 |
| CRAIG | 5% | 3 | 50.3 ± 2.4 | 50.4 ± 2.4 | 4.8 ± 0.2 | 4.8 ± 0.2 | 0.0 ± 0.0 |
| CRAIG | 10% | 3 | 79.0 ± 1.6 | 39.6 ± 0.8 | 4.9 ± 0.1 | 4.9 ± 0.1 | 0.0 ± 0.0 |
| CRAIG (unweighted) | 5% | 3 | 50.3 ± 2.4 | 50.4 ± 2.4 | 4.8 ± 0.2 | 50.4 ± 2.4 | 0.0 ± 0.0 |
| CRAIG (unweighted) | 10% | 3 | 79.0 ± 1.6 | 39.6 ± 0.8 | 4.9 ± 0.1 | 39.6 ± 0.8 | 0.0 ± 0.0 |
| EPIC | 5% | 3 | 20.3 ± 2.1 | 20.3 ± 2.1 | 2.3 ± 0.0 | 2.3 ± 0.0 | 1.0 ± 1.0 |
| EPIC | 10% | 3 | 7.1 ± 0.7 | 3.5 ± 0.4 | 0.8 ± 0.1 | 0.8 ± 0.1 | 4.7 ± 2.5 |
| EL2N-hard | 5% | 3 | 84.5 ± 6.6 | 84.6 ± 6.6 | 84.6 ± 6.6 | 84.6 ± 6.6 | 0.0 ± 0.0 |
| EL2N-hard | 10% | 3 | 95.5 ± 4.1 | 47.8 ± 2.0 | 47.8 ± 2.0 | 47.8 ± 2.0 | 0.0 ± 0.0 |
| EL2N-easy | 5% | 3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 19.7 ± 0.6 |
| EL2N-easy | 10% | 3 | 0.1 ± 0.1 | 0.0 ± 0.1 | 0.0 ± 0.1 | 0.0 ± 0.1 | 18.7 ± 1.5 |
| Random + SPARE | 5% | 3 | 5.3 ± 0.4 | 5.3 ± 0.4 | 5.3 ± 0.4 | 62.6 ± 12.7 | 0.3 ± 0.6 |
| Random + SPARE | 10% | 3 | 9.9 ± 0.4 | 5.0 ± 0.2 | 5.0 ± 0.2 | 60.2 ± 11.5 | 0.0 ± 0.0 |
| CRAIG + SPARE | 5% | 3 | 50.3 ± 2.4 | 50.4 ± 2.4 | 4.8 ± 0.2 | 59.8 ± 9.9 | 0.0 ± 0.0 |
| CRAIG + SPARE | 10% | 3 | 79.0 ± 1.6 | 39.6 ± 0.8 | 4.9 ± 0.1 | 59.7 ± 10.1 | 0.0 ± 0.0 |
| Strat. random (equal) | 5% | 3 | 52.4 ± 10.9 | 52.4 ± 10.9 | 5.2 ± 0.4 | 59.8 ± 10.2 | 0.0 ± 0.0 |
| Strat. random (equal) | 10% | 3 | 79.8 ± 9.6 | 39.9 ± 4.8 | 5.2 ± 0.1 | 59.9 ± 10.1 | 0.0 ± 0.0 |
| GC-FL (equal) [ours] | 5% | 3 | 56.0 ± 10.1 | 56.0 ± 10.1 | 4.8 ± 0.2 | 59.6 ± 10.0 | 0.0 ± 0.0 |
| GC-FL (equal) [ours] | 10% | 3 | 89.7 ± 6.8 | 44.9 ± 3.4 | 4.9 ± 0.1 | 59.7 ± 10.1 | 0.0 ± 0.0 |
| Oracle GC-FL (true groups) | 5% | 3 | 79.9 ± 0.0 | 80.0 ± 0.0 | 5.0 ± 0.0 | 80.0 ± 0.0 | 0.0 ± 0.0 |
| Oracle GC-FL (true groups) | 10% | 3 | 100.0 ± 0.0 | 50.1 ± 0.0 | 5.0 ± 0.0 | 80.0 ± 0.0 | 0.0 ± 0.0 |


**EPIC's isolation filter on the full data** (per-class medoids by facility location; clusters of size 1 are dropped):

| Medoids per class | seeds | Data dropped (%) | Minority share of dropped (%) | Minority examples removed (%) |
|---|---|---|---|---|
| 5% | 3 | 2.2 ± 0.1 | 76.0 ± 5.9 | 33.2 ± 1.9 |
| 10% | 3 | 5.8 ± 0.2 | 60.6 ± 2.7 | 70.5 ± 1.2 |
| 20% | 3 | 12.7 ± 0.3 | 35.6 ± 1.0 | 90.4 ± 1.4 |
| 30% | 3 | 20.3 ± 0.3 | 23.5 ± 0.6 | 95.3 ± 1.7 |


The diagnostics above use a 2-epoch warm-up, whose clusters are less pure (see *Cluster purity* below). With the 1-epoch warm-up used for the training runs, the per-cluster budget keeps more minority examples:

Corr 0.95, 1-epoch warm-up (the setting used for the training runs).

| Method | Budget | seeds | Minority kept (%) | Minority mass, training weights (%) | Empty groups (/25) |
|---|---|---|---|---|---|
| Random + SPARE | 5% | 3 | 5.3 ± 0.4 | 79.3 ± 2.9 | 0.3 ± 0.6 |
| Random + SPARE | 10% | 3 | 9.9 ± 0.4 | 78.5 ± 2.3 | 0.0 ± 0.0 |
| CRAIG + SPARE | 5% | 3 | 36.7 ± 8.5 | 78.2 ± 2.5 | 0.0 ± 0.0 |
| CRAIG + SPARE | 10% | 3 | 60.4 ± 10.8 | 78.2 ± 2.5 | 0.0 ± 0.0 |
| EPIC | 5% | 3 | 20.3 ± 0.9 | 3.6 ± 0.8 | 0.0 ± 0.0 |
| EPIC | 10% | 3 | 16.3 ± 4.3 | 2.2 ± 1.0 | 0.7 ± 1.2 |
| Strat. random (equal) | 5% | 3 | 78.1 ± 2.5 | 78.3 ± 2.5 | 0.0 ± 0.0 |
| Strat. random (equal) | 10% | 3 | 97.0 ± 4.5 | 78.3 ± 2.4 | 0.0 ± 0.0 |
| GC-FL (equal) [ours] | 5% | 3 | 78.5 ± 2.0 | 78.2 ± 2.6 | 0.0 ± 0.0 |
| GC-FL (equal) [ours] | 10% | 3 | 99.3 ± 1.2 | 78.3 ± 2.5 | 0.0 ± 0.0 |
| Oracle GC-FL (true groups) | 5% | 3 | 79.9 ± 0.0 | 80.0 ± 0.0 | 0.0 ± 0.0 |
| Oracle GC-FL (true groups) | 10% | 3 | 100.0 ± 0.0 | 80.0 ± 0.0 | 0.0 ± 0.0 |


![Left: share of all minority examples kept vs budget. Right: minority share of the weighted mass under each method's CRAIG-style weights (log scale); the dashed line is the full-data minority rate.](../figures/taskA/minority_kept_and_mass.png){width=95%}

**Training on the subsets (corr 0.99).**

Corr 0.99; equal-step protocol (every run takes the SGD steps of 20 full-data epochs); 1-epoch warm-up; test metrics at the best-validation-WGA checkpoint (ties go to the earliest checkpoint); final-epoch WGA uses no model selection.

| Method | Budget | seeds | WGA (%) | Minority acc. (%) | Avg acc. (%) | Final-epoch WGA (%) | # minority examples kept |
|---|---|---|---|---|---|---|---|
| ERM (full data) | 100% | 3 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20.0 ± 0.0 | 11.3 ± 4.2 | all |
| SPARE (full data) | 100% | 3 | 69.3 ± 2.7 | 88.2 ± 1.2 | 90.0 ± 1.2 | 62.0 ± 6.9 | all |
| Random + SPARE | 5% | 3 | 0.2 ± 0.4 | 24.4 ± 3.6 | 39.3 ± 2.9 | 0.4 ± 0.7 | 28 ± 4 |
| CRAIG + SPARE | 5% | 3 | 45.5 ± 13.8 | 79.0 ± 2.5 | 82.6 ± 1.9 | 40.8 ± 12.9 | 228 ± 25 |
| EPIC | 5% | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20.0 ± 0.0 | 0.0 ± 0.0 | 104 ± 29 |
| EPIC + SPARE | 5% | 3 | 23.8 ± 20.2 | 65.2 ± 8.9 | 71.5 ± 7.2 | 21.1 ± 25.0 | 103 ± 21 |
| Strat. random (equal) | 5% | 3 | 70.8 ± 1.7 | 88.7 ± 0.6 | 90.0 ± 0.3 | 70.9 ± 4.5 | 483 ± 0 |
| GC-FL (equal) [ours] | 5% | 3 | 58.8 ± 9.8 | 85.9 ± 2.6 | 87.7 ± 2.0 | 55.4 ± 9.2 | 483 ± 0 |
| Oracle GC-FL (true groups) | 5% | 3 | 57.9 ± 10.0 | 87.0 ± 0.8 | 88.7 ± 0.3 | 56.2 ± 7.3 | 483 ± 0 |
| Random + SPARE | 10% | 2 | 12.1 ± 14.6 | 44.9 ± 11.9 | 55.5 ± 9.2 | 10.6 ± 11.8 | 48 ± 12 |
| CRAIG + SPARE | 10% | 2 | 55.3 ± 6.1 | 83.7 ± 1.5 | 86.4 ± 1.4 | 49.6 ± 10.4 | 308 ± 13 |
| EPIC | 10% | 2 | 0.0 ± 0.0 | 0.0 ± 0.0 | 20.0 ± 0.0 | 0.0 ± 0.0 | 88 ± 13 |
| EPIC + SPARE | 10% | 2 | 18.3 ± 25.8 | 53.3 ± 7.0 | 62.5 ± 5.6 | 18.3 ± 25.8 | 88 ± 13 |
| Strat. random (equal) | 10% | 2 | 72.6 ± 7.7 | 88.0 ± 1.7 | 89.6 ± 0.8 | 71.7 ± 0.5 | 483 ± 0 |
| GC-FL (equal) [ours] | 10% | 2 | 56.4 ± 5.7 | 86.8 ± 0.6 | 88.3 ± 0.8 | 49.7 ± 8.7 | 483 ± 0 |


**When the budget binds (corr 0.95).** At 0.99 the per-cell budget is large enough to keep every inferred minority example, so GC-FL and stratified random coincide in *which* minority points they keep. At 0.95 there are ≈ 2,400 minority examples; a 5% budget keeps most of them, a 2% budget only about a third.

Corr 0.95; equal-step protocol (every run takes the SGD steps of 20 full-data epochs); 1-epoch warm-up; test metrics at the best-validation-WGA checkpoint (ties go to the earliest checkpoint); final-epoch WGA uses no model selection.

| Method | Budget | seeds | WGA (%) | Minority acc. (%) | Avg acc. (%) | Final-epoch WGA (%) | # minority examples kept |
|---|---|---|---|---|---|---|---|
| ERM (full data) | 100% | 3 | 76.6 ± 6.7 | 90.8 ± 1.8 | 92.6 ± 1.4 | 67.9 ± 10.0 | all |
| SPARE (full data) | 100% | 3 | 86.8 ± 4.5 | 95.4 ± 0.2 | 96.1 ± 0.2 | 87.5 ± 2.8 | all |
| Random + SPARE | 2% | 3 | 1.0 ± 1.7 | 48.6 ± 3.6 | 58.2 ± 2.9 | 0.5 ± 0.9 | 52 ± 3 |
| CRAIG + SPARE | 2% | 3 | 63.8 ± 3.5 | 84.2 ± 0.7 | 86.1 ± 0.4 | 64.1 ± 8.4 | 381 ± 85 |
| Strat. random (equal) | 2% | 3 | 79.1 ± 4.9 | 91.2 ± 0.5 | 90.8 ± 0.7 | 82.3 ± 1.0 | 751 ± 24 |
| GC-FL (equal) [ours] | 2% | 3 | 82.3 ± 1.0 | 90.8 ± 0.4 | 90.8 ± 0.2 | 82.3 ± 1.4 | 749 ± 22 |
| Oracle GC-FL (true groups) | 2% | 3 | 82.1 ± 3.7 | 91.3 ± 0.7 | 91.3 ± 1.0 | 83.3 ± 3.6 | 768 ± 0 |
| Random + SPARE | 5% | 3 | 38.8 ± 17.1 | 69.3 ± 5.3 | 74.9 ± 4.4 | 37.3 ± 17.5 | 127 ± 9 |
| CRAIG + SPARE | 5% | 3 | 80.0 ± 2.2 | 91.3 ± 0.2 | 92.3 ± 0.4 | 80.5 ± 2.8 | 883 ± 205 |
| Strat. random (equal) | 5% | 3 | 90.3 ± 1.0 | 94.9 ± 0.3 | 94.9 ± 0.4 | 90.4 ± 1.3 | 1876 ± 61 |
| GC-FL (equal) [ours] | 5% | 3 | 89.6 ± 1.6 | 94.3 ± 0.4 | 94.2 ± 0.5 | 90.3 ± 1.4 | 1886 ± 47 |


**Findings.**

1. **Weighted coresets do not erase the minority; they copy the bias.** At a 5% budget CRAIG keeps 50.3% of all minority examples (random: 5.3%), because minority gradients are isolated, so they become their own medoids. As the budget grows they are also picked earlier in the greedy order than majority medoids (mean normalised rank, minority vs majority: 0.50 vs 0.50 at 5%, 0.42 vs 0.55 at 10%, 0.28 vs 0.57 at 20%). But each minority medoid represents only 1.9 points on average (majority: 38.4), so their weighted mass is 4.8%, the same as the full data's 5.0%. Unweighted CRAIG accidentally upweights the minority to 50.4% of the mass. *The weights, not the points, decide robustness.*
2. **Robustness filters and easy-example pruning do erase it.** Minority examples make up 76.0% of the points EPIC's filter drops (base rate 5.0%); at 10% medoids it removes 70.5% of all minority examples while dropping only 5.8% of the data. EL2N-easy leaves 19.7 of the 20 minority groups empty. Trained at 0.99 with SPARE weights on both, EPIC+SPARE reaches 23.8 ± 20.2 WGA at 5% vs 45.5 ± 13.8 for the same pipeline without the isolation filter (CRAIG+SPARE); the direction matches the diagnostics, but with 3 seeds and this spread the training difference is not significant. EPIC without reweighting stays at 0.0 ± 0.0.
3. **Once SPARE sets the mass, coverage decides WGA, and the per-cluster budget provides it.** All SPARE-reweighted subsets give the minority a similar mass, but Random+SPARE spreads it over only 28 distinct minority examples at 5% and reaches 0.2 ± 0.4 WGA, while stratified random (70.8 ± 1.7) and GC-FL (58.8 ± 9.8) both keep 483; with 5% of the data, stratified random matches full-data SPARE (69.3 ± 2.7) and GC-FL comes within about ten points. The gain comes from the **per-cluster budget**, not from facility location: at 0.99 stratified random is as good as or better than GC-FL, and even facility location inside the *true* groups (oracle GC-FL, 57.9 ± 10.0) does not beat it; at corr 0.95 and 5% the two are tied (89.6 ± 1.6 vs 90.3 ± 1.0). Only when the budget binds hard (2%, where ≈ 749 of the ≈ 2,400 minority examples fit) is GC-FL better on average and less variable (82.3 ± 1.0 vs 79.1 ± 4.9); with 3 seeds this is a hint, not yet a result.

*Cluster purity.* SPARE's inferred clusters are what make the constraint label-free. With a 1-epoch warm-up they recover the minority groups almost completely (minority recall 96.8 ± 4.8%, purity 99.7 ± 0.5%, 3 seeds; recall is below 100% on two of the three seeds, although every silhouette score stays above SPARE's 0.9 threshold, so the power stays at p = 1); with 2 epochs the silhouette score picks fewer clusters and recall drops to 62.9 ± 17.8% (3 seeds), and with 5 epochs to 21.7 ± 5.2% (3 seeds).

**Limitations.** (i) *Toy data:* one synthetic dataset (SpuCoMNIST) with a colour shortcut that a LeNet learns in one epoch; real benchmarks (Waterbirds, CelebA, SpuCoAnimals) have weaker, noisier group structure. (ii) *Dependence on cluster purity:* GC-FL inherits SPARE's group inference; with a longer warm-up the inferred clusters merge minority groups into majority clusters and the constraint protects the wrong cells. (iii) *Small-sample noise:* validation minority groups have only ≈ 3–30 examples at corr 0.99, so model selection is noisy, and we have 2–3 training seeds. (iv) *Cost:* selection needs a warm-up pass and per-class pairwise distances (O(n_c²) memory), which we did not charge to the training budget here; with 5-dimensional gradient features lazy greedy takes a few seconds per class. (v) The training recipe (lr 10⁻²) differs from the teammate's (10⁻³), which changes how robust full-data ERM is at 0.95.

# 4. Planned experiments (before the Dec 11 report)

1. **Seeds and budgets:** 3–5 seeds for every training row; budgets 1%, 2%, 5%, 10%, 30%; the remaining baselines (CRAIG and Random without SPARE, EL2N-easy/hard, unweighted CRAIG) trained, and the equal-*epoch* protocol for the speed/accuracy trade-off with wall-clock time.
2. **When does facility location matter?** Sweep the budget down to where the per-cell constraint binds and compare GC-FL with stratified random and the oracle (true groups); ablate the allocation rule (equal / sqrt / proportional), features (gradient vs embedding), warm-up length, and periodic reselection (CRAIG-style) vs static.
3. **Harder data and theory:** SpuCoAnimals or Waterbirds; correlation from 0.9 to 0.995; a short argument for why CRAIG's weights preserve the group mass (γ sums to the class size, and isolated minority points become singleton medoids), and when a partition matroid keeps a (1 − 1/e) guarantee per cell.

**Contributions (template).** [Name 1] implemented the data pipeline and SPARE inference and ran the reference experiments. [Name 2] implemented facility location (lazy greedy), CRAIG, EPIC and EL2N selection and the diagnostics. [Name 3] implemented GC-FL and the stratified baseline and ran the training experiments. [Name 4] wrote the analysis scripts and figures. [Name 5] wrote the related work and the report. All members discussed the reframing and the results.

*Reproducibility.* Setup in `README.md` (`requirements.txt`); the exact run commands are in `experiments/taskA_jobs.sh`. All numbers are generated from `results/**/*.jsonl` by `analysis/make_tables.py` and `analysis/build_reports.py` (no hand-typed numbers). Code: `selection/` (facility location, methods), `spare.py`, `train.py`, `experiments/taskA_*.py`. Assumptions: CRAIG weights are used as sampling probabilities; EPIC is approximated by facility-location medoids with singleton clusters dropped (up to 3 rounds); GC-FL's equal allocation water-fills leftover budget into larger cells.
