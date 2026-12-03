---
title: "Making Group-Aware Data Selection Robust: Trajectories, Label Noise and Pruning"
subtitle: "CS 260D final project — data-selection extensions (follow-up to Task A) · preliminary results"
---

*Task A showed that giving each SPARE-inferred group its own budget keeps worst-group accuracy (WGA) close to full-data SPARE with 2–5% of the data, but only when the inferred groups are clean. Here we stress that pipeline in three ways the lectures suggest. (E1) Inferring groups from a training **trajectory**, as S2L does with loss trajectories, removes the need to pick SPARE's warm-up epoch, and a 48× smaller proxy model also works. (E2) **Label noise impersonates minority groups**: SPARE upsamples flipped labels as if they were minority examples, and standard loss-based noise filters delete the real minority; a trajectory rule applied only inside the minority clusters recovers part of the loss. (E3) In **pruning**, the data used for fine-tuning matters more than the data used to score weights: after 90% magnitude pruning, fine-tuning on a group-balanced 5% subset gives higher WGA than a random 5% subset or the full data without reweighting, as long as SPARE's groups are right (it fails on the seed where they are not).*

# 1. Motivation

Task A (`reports/taskA_summary.pdf`) found that for data selection under a spurious correlation, the *weights* decide how much the minority counts, and a per-inferred-group budget (stratified random, or facility location inside each cell: GC-FL) decides how many distinct minority examples carry that weight. Everything rests on SPARE's group inference: k-means on the softmax outputs of an early model. Three questions follow from the course material.

* **Which snapshot?** SPARE clusters one early checkpoint. If the warm-up is too long, the model starts learning the digit shape, minority outputs move toward the majority, and the clusters merge (Task A: GC-FL at 2% fell from about 82 to 15–55 WGA with a 5-epoch warm-up). S2L (lecture 11) clusters *loss trajectories* of a small proxy model because examples with similar trajectories have similar gradients. Does a trajectory make group inference robust to the warm-up length, and can a small proxy provide it?
* **Minority or mislabeled?** CRUST and EPIC (lecture 11) treat isolated gradients as noise or poison. On SpuCoMNIST, a majority example whose label is flipped keeps the colour of its *original* class, so it lands in exactly the same (label ≠ colour) cell as a true minority example. Does SPARE then upsample noise, and can noise be removed without removing the minority?
* **Data for pruning.** SNIP (lecture 12) scores weights by |θ · ∂L/∂θ| on a batch of data (we apply it to a trained network, i.e. first-order Taylor saliency, not at initialization), and pruned networks are then fine-tuned on data. Both steps are data selection. Does a group-balanced batch preserve WGA better than a random one (the question behind our teammates' pruning study)?

# 2. Related work

*Group inference.* SPARE (Yang et al., AISTATS'24) clusters early outputs per class and upsamples small clusters by 1/|cluster|^p, with p = 2 when the class's silhouette score is below 0.9; JTT (Liu et al., ICML'21) upweights examples an early ERM model misclassifies. *Trajectories.* S2L (Yang et al., NeurIPS'24) clusters loss trajectories of a small proxy model to select data for a large model; dataset cartography and forgetting statistics (Swayamdipta et al., 2020; Toneva et al., ICLR'19) also use per-example training dynamics. *Noisy labels.* CRUST (Mirzasoleiman et al., NeurIPS'20) selects medoids in gradient space; DivideMix (Li et al., ICLR'20) fits a 2-component Gaussian mixture to per-example losses and treats the high-loss component as noisy; EPIC (Yang et al., ICML'23) drops isolated points. All of these treat "hard to fit" as "suspicious", which is exactly what a minority example is under a spurious correlation. *Pruning.* SNIP (Lee et al., ICLR'19) and GraSP score weights with data at initialization; lottery-ticket rewinding and fine-tuning (Frankle & Carbin, 2019; Renda et al., 2020) retrain the pruned network. Hooker et al. (2020) show that pruning hurts under-represented classes most. **Gap:** we know of no work that (i) uses trajectories for *label-free group inference*, (ii) studies how label noise interacts with group-inference reweighting, or (iii) treats SNIP's calibration batch and the fine-tuning set as group-aware data selection.

# 3. Setup

SpuCoMNIST (5 digit-pair classes × 5 background colours = 25 groups, large colour patch), LeNet, SGD (lr 0.01, momentum 0.9, weight decay 5·10⁻⁴, batch 64), as in Task A. **Trajectories:** ERM on the full training set for 5 epochs with 4 checkpoints per epoch, storing every example's softmax output and loss; proxies are LeNet (61581 parameters) and a TinyNet with one strided convolution (1289 parameters, 48× smaller). **Group inference:** SPARE's per-class k-means with k ∈ [2, 5] chosen by silhouette, on (a) one snapshot, (b) the concatenated softmax outputs over a window of checkpoints ("trajectory"), or (c) the log-loss trajectory. **Training:** the Task A equal-step protocol (every run takes the SGD steps of 20 full-data epochs), test metrics at the best validation-WGA checkpoint, 3 seeds. Group labels are used only for model selection, diagnostics and oracle rows. **Label noise:** a fixed random 5% of training labels (the same draw for every seed) are flipped to a uniformly random other class (validation and test stay clean). **Facility-location features** for GC-FL always come from the 1-epoch LeNet snapshot; the grouping spec changes only the clusters. **Pruning:** a dense LeNet trained 20 epochs (ERM or SPARE), global unstructured pruning of all conv/linear weights, then fine-tuning with the mask fixed for one full-data epoch of SGD steps, keeping the best validation-WGA checkpoint.

# 4. E1: trajectories make group inference robust to the warm-up length

Minority recall (%) of SPARE-style group inference: share of true minority examples that land in a cluster dominated by a minority group (mean ± std over 3 seeds; no label noise).

| Grouping features | LeNet c0.95 | LeNet c0.99 | TinyNet c0.95 | TinyNet c0.99 |
|---|---|---|---|---|
| snapshot 0.25 ep | 100.0 ± 0.0 | 100.0 ± 0.0 | 100.0 ± 0.0 | 97.0 ± 5.3 |
| snapshot 0.5 ep | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.4 ± 0.7 | 97.0 ± 5.3 |
| snapshot 1 ep | 95.7 ± 7.4 | 100.0 ± 0.0 | 96.2 ± 2.9 | 100.0 ± 0.0 |
| snapshot 2 ep | 82.7 ± 7.8 | 100.0 ± 0.0 | 79.8 ± 7.7 | 99.9 ± 0.1 |
| snapshot 3 ep | 38.8 ± 4.8 | 99.5 ± 0.8 | 67.4 ± 17.8 | 99.5 ± 0.1 |
| snapshot 5 ep | 20.2 ± 11.6 | 94.0 ± 10.2 | 68.2 ± 10.4 | 89.5 ± 12.4 |
| trajectory 0–1 ep | 100.0 ± 0.0 | 100.0 ± 0.0 | 99.9 ± 0.0 | 100.0 ± 0.0 |
| trajectory 0–2 ep | 99.8 ± 0.3 | 100.0 ± 0.0 | 99.2 ± 0.3 | 100.0 ± 0.0 |
| trajectory 0–5 ep | 99.0 ± 1.7 | 100.0 ± 0.0 | 88.4 ± 9.6 | 99.9 ± 0.1 |
| trajectory 1–5 ep | 92.4 ± 6.2 | 100.0 ± 0.0 | 80.6 ± 8.5 | 99.9 ± 0.1 |
| loss trajectory 0–5 ep | 97.1 ± 4.8 | 99.9 ± 0.1 | 88.9 ± 0.5 | 98.8 ± 0.6 |


![Minority recall of SPARE's clusters vs the warm-up length at which the snapshot is taken (solid), and with the 0–5 epoch trajectory (dashed). 3 seeds.](../figures/ext/e1_recall_vs_warmup.png){width=92%}

At correlation 0.95, a LeNet snapshot recovers the minority groups only very early: minority recall is 95.7% at 1 epoch, 38.8% at 3 and 20.2% at 5 epochs, because ERM learns the digit shape and minority outputs move toward their class. Clustering the **trajectory over the same 5 epochs keeps 99.0%**: the early checkpoints, where groups are separated by colour, stay in the features. A window that *skips* the first epoch (1–5 ep) drops to 92.4%, so the gain comes from keeping the early phase, not from averaging. The TinyNet proxy learns the shape more slowly, so its snapshots degrade less (68.2% at 5 epochs) and its trajectory reaches 88.4%. The loss trajectory alone also separates minority from majority (97.1%), but silhouette then picks k = 2 per class, merging the four minority colours of a class into one cluster. At correlation 0.99 every variant works, because the colour dominates for all 5 epochs.

**Training on the selected subsets (2% budget, corr 0.95).**

Corr 0.95, 2% budget, equal-step protocol (SGD steps of 20 full-data epochs), test metrics at the best-validation-WGA checkpoint.

| Group inference | Method | seeds | WGA (%) | Avg acc. (%) | # minority kept |
|---|---|---|---|---|---|
| LeNet snapshot @1 ep (tuned warm-up) | Strat. random | 3 | 70.1 ± 14.9 | 89.0 ± 3.2 | 752 ± 26 |
| LeNet snapshot @1 ep (tuned warm-up) | GC-FL | 3 | 71.1 ± 21.8 | 89.1 ± 3.2 | 748 ± 29 |
| LeNet snapshot @5 ep | Strat. random | 3 | 36.6 ± 16.9 | 76.3 ± 7.1 | 397 ± 88 |
| LeNet snapshot @5 ep | GC-FL | 3 | 60.6 ± 1.8 | 84.0 ± 1.9 | 548 ± 27 |
| LeNet trajectory 0–5 ep [ours] | Strat. random | 3 | 49.5 ± 41.4 | 82.9 ± 12.5 | 735 ± 28 |
| LeNet trajectory 0–5 ep [ours] | GC-FL | 3 | 48.1 ± 32.9 | 83.9 ± 8.4 | 718 ± 34 |
| TinyNet snapshot @1 ep | Strat. random | 3 | 51.5 ± 36.7 | 83.2 ± 11.1 | 714 ± 27 |
| TinyNet snapshot @1 ep | GC-FL | 3 | 48.8 ± 35.4 | 83.1 ± 7.7 | 699 ± 20 |
| TinyNet trajectory 0–5 ep [ours] | Strat. random | 3 | 14.0 ± 24.2 | 56.9 ± 17.6 | 643 ± 20 |
| TinyNet trajectory 0–5 ep [ours] | GC-FL | 3 | 8.1 ± 14.0 | 55.0 ± 14.4 | 627 ± 17 |
| LeNet snapshot @1 ep, p=1 | Strat. random | 3 | 79.0 ± 5.0 | 90.9 ± 0.7 | 752 ± 26 |
| LeNet snapshot @1 ep, p=1 | GC-FL | 3 | 83.9 ± 0.5 | 91.0 ± 0.5 | 748 ± 29 |
| LeNet snapshot @5 ep, p=1 | Strat. random | 3 | 36.6 ± 16.9 | 76.3 ± 7.1 | 397 ± 88 |
| LeNet snapshot @5 ep, p=1 | GC-FL | 3 | 60.6 ± 1.8 | 84.0 ± 1.9 | 548 ± 27 |
| LeNet trajectory 0–5 ep, p=1 [ours] | Strat. random | 3 | 80.8 ± 3.7 | 90.9 ± 0.4 | 735 ± 28 |
| LeNet trajectory 0–5 ep, p=1 [ours] | GC-FL | 3 | 79.8 ± 1.2 | 90.3 ± 0.6 | 718 ± 34 |
| TinyNet trajectory 0–5 ep, p=1 [ours] | Strat. random | 3 | 75.0 ± 2.5 | 89.5 ± 0.6 | 643 ± 20 |
| TinyNet trajectory 0–5 ep, p=1 [ours] | GC-FL | 3 | 72.7 ± 5.6 | 88.9 ± 1.0 | 627 ± 17 |


![WGA of 2% subsets selected with each group inference (SPARE power fixed to p = 1), mean ± std over 3 seeds.](../figures/ext/e1_wga_by_grouping.png){width=85%}

*A hidden confound.* With SPARE's default rule, trajectory grouping was unstable (stratified random 49.5 ± 41.4, TinyNet trajectory 14.0 ± 24.2). The cause is the weighting, not the grouping: concatenated trajectories have lower silhouette scores (0.88–0.93, vs mostly 0.96–0.99 for a 1-epoch snapshot), so some classes fall below SPARE's 0.9 threshold and get power p = 2, which upsamples their minority clusters quadratically and drowns the majority of that class. Fixing p = 1 for every grouping isolates the effect of the clusters:

* the **trajectory avoids most of the cost of a too-long warm-up**: stratified random 80.8 ± 3.7 and GC-FL 79.8 ± 1.2 vs 79.0 ± 5.0 and 83.9 ± 0.5 with the hand-tuned 1-epoch snapshot, against 36.6 ± 16.9 and 60.6 ± 1.8 with the 5-epoch snapshot. For stratified random it matches the tuned snapshot; for GC-FL it is a few points below it on every seed. (GC-FL's facility-location *features* still come from the 1-epoch snapshot in every row; only the *clusters* change);
* **a 48× smaller proxy gets most of the way** (S2L's "small to large"): TinyNet trajectories give 75.0 ± 2.5 (stratified random) and 72.7 ± 5.6 (GC-FL) when the LeNet is trained on the subsets, below the LeNet trajectory; we did not run a TinyNet-snapshot control with p = 1. The proxy's 5-epoch trajectory took 34 s vs 70 s of training time for LeNet, but these runs shared the CPU with other jobs, so the timing is only indicative;
* the SPARE power rule is itself a fragility: even the 1-epoch snapshot loses WGA with the default rule (70.1 ± 14.9 vs 79.0 ± 5.0 with p = 1), because one seed's class falls just below the threshold. The same holds in E2: switching to p = 1 changes only seed 2 (seeds 0–1 are identical under both rules), so every "p = 1 gain" in E2 comes from that one seed.

# 5. E2: label noise impersonates minority groups

Flipped labels impersonate minority groups: share of noisy examples that SPARE puts into minority clusters (which it then upsamples).

| Corr. | Noise | Proxy | Grouping | Minority recall (%) | Noisy examples in minority clusters (%) | Noise share of minority clusters (%) |
|---|---|---|---|---|---|---|
| 0.95 | 2% | lenet | snapshot 1 ep | 96.0 ± 7.0 | 95.7 ± 5.8 | 28.8 ± 0.2 |
| 0.95 | 2% | tiny | snapshot 1 ep | 98.3 ± 1.0 | 99.2 ± 0.1 | 28.5 ± 0.3 |
| 0.95 | 2% | lenet | trajectory 0–5 ep | 98.4 ± 2.7 | 99.2 ± 0.0 | 28.8 ± 0.4 |
| 0.95 | 2% | tiny | trajectory 0–5 ep | 95.5 ± 0.5 | 99.2 ± 0.0 | 29.1 ± 0.1 |
| 0.95 | 5% | lenet | snapshot 1 ep | 99.7 ± 0.5 | 98.8 ± 0.0 | 50.9 ± 0.1 |
| 0.95 | 5% | tiny | snapshot 1 ep | 99.3 ± 0.4 | 98.8 ± 0.0 | 50.9 ± 0.0 |
| 0.95 | 5% | lenet | trajectory 0–5 ep | 98.0 ± 2.2 | 98.9 ± 0.1 | 51.3 ± 0.5 |
| 0.95 | 5% | tiny | trajectory 0–5 ep | 97.5 ± 0.4 | 98.8 ± 0.0 | 51.3 ± 0.0 |
| 0.99 | 1% | lenet | snapshot 1 ep | 100.0 ± 0.0 | 100.0 ± 0.0 | 50.0 ± 0.0 |
| 0.99 | 1% | tiny | snapshot 1 ep | 100.0 ± 0.0 | 100.0 ± 0.0 | 50.0 ± 0.0 |
| 0.99 | 1% | lenet | trajectory 0–5 ep | 100.0 ± 0.0 | 100.0 ± 0.0 | 50.0 ± 0.0 |
| 0.99 | 1% | tiny | trajectory 0–5 ep | 100.0 ± 0.0 | 100.0 ± 0.0 | 50.0 ± 0.1 |


Whatever the grouping, about 99% of flipped labels land in SPARE's minority clusters, and at 5% noise they make up 51% of those clusters, so SPARE spends 41% of its sampling weight on wrong labels. Worse, a flipped example *looks like a majority example of its original class* (that class's digit on that class's colour) but carries another label; upsampling it teaches the model to mislabel the majority.

**Training with 5% label noise (SPARE power p = 1, as motivated by E1).**

Corr 0.95, label noise 5% (train only), equal-step protocol; SPARE power fixed to p = 1. Mass = share of the training sampling weight carried by noisy / true-minority examples.

| Method | Budget | Noise filter | seeds | WGA (%) | Avg acc. (%) | Noise mass (%) | Minority mass (%) | Noise removed (%) | Minority removed (%) |
|---|---|---|---|---|---|---|---|---|---|
| SPARE (full data) | 100% | no filter | 3 | 67.7 ± 4.3 | 82.3 ± 0.7 | 40.8 ± 0.1 | 39.2 ± 0.1 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| SPARE (full data) | 100% | oracle (true noise labels) | 3 | 83.9 ± 6.9 | 95.4 ± 0.8 | 0.0 ± 0.0 | 79.9 ± 0.1 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| SPARE (full data) | 100% | trajectory GMM in minority clusters [ours] | 3 | 47.9 ± 36.3 | 86.4 ± 7.3 | 6.8 ± 2.3 | 72.3 ± 1.5 | 91.2 ± 4.4 | 20.9 ± 19.7 |
| SPARE (full data) | 100% | trajectory persistence rule [ours] | 3 | 80.9 ± 0.1 | 91.0 ± 0.7 | 19.0 ± 2.2 | 60.9 ± 2.1 | 68.6 ± 4.4 | 2.0 ± 0.7 |
| Strat. random | 5% | no filter | 3 | 35.7 ± 3.8 | 72.8 ± 0.8 | 40.8 ± 1.3 | 39.2 ± 1.3 | 0.0 ± 0.0 | 0.0 ± 0.0 |
| Strat. random | 5% | oracle (true noise labels) | 3 | 90.2 ± 1.2 | 94.7 ± 0.7 | 0.0 ± 0.0 | 79.9 ± 0.1 | 100.0 ± 0.0 | 0.0 ± 0.0 |
| Strat. random | 5% | trajectory GMM in minority clusters [ours] | 3 | 36.9 ± 39.1 | 84.3 ± 7.8 | 6.8 ± 2.4 | 72.4 ± 1.5 | 91.2 ± 4.4 | 20.9 ± 19.7 |
| Strat. random | 5% | trajectory persistence rule [ours] | 3 | 70.6 ± 1.3 | 86.8 ± 1.7 | 19.3 ± 1.9 | 60.6 ± 1.8 | 68.6 ± 4.4 | 2.0 ± 0.7 |


Corr 0.95, label noise 0% (train only), equal-step protocol; SPARE power fixed to p = 1. Mass = share of the training sampling weight carried by noisy / true-minority examples.

| Method | Budget | Noise filter | seeds | WGA (%) | Avg acc. (%) | Noise mass (%) | Minority mass (%) | Noise removed (%) | Minority removed (%) |
|---|---|---|---|---|---|---|---|---|---|
| SPARE (full data) | 100% | no filter | 3 | 88.0 ± 1.6 | 95.6 ± 0.4 | 0.0 ± 0.0 | 78.5 ± 2.5 | – | 0.0 ± 0.0 |
| SPARE (full data) | 100% | trajectory GMM in minority clusters [ours] | 3 | 6.0 ± 8.8 | 67.6 ± 0.7 | 0.0 ± 0.0 | 76.4 ± 3.9 | – | 68.1 ± 6.2 |
| SPARE (full data) | 100% | trajectory persistence rule [ours] | 3 | 85.4 ± 3.0 | 94.4 ± 1.2 | 0.0 ± 0.0 | 78.5 ± 2.5 | – | 2.2 ± 0.2 |
| Strat. random | 5% | no filter | 3 | 89.6 ± 0.4 | 94.7 ± 0.3 | 0.0 ± 0.0 | 78.6 ± 2.4 | – | 0.0 ± 0.0 |
| Strat. random | 5% | trajectory GMM in minority clusters [ours] | 3 | 1.7 ± 1.7 | 65.5 ± 2.7 | 0.0 ± 0.0 | 76.5 ± 3.8 | – | 68.1 ± 6.2 |
| Strat. random | 5% | trajectory persistence rule [ours] | 3 | 85.9 ± 4.5 | 93.8 ± 1.0 | 0.0 ± 0.0 | 78.6 ± 2.4 | – | 2.2 ± 0.2 |


![WGA with 5% label noise by noise filter (p = 1, mean ± std over 3 seeds).](../figures/ext/e2_wga_by_filter_p1.png){width=85%}

**Findings.**

1. **Noise erases SPARE's advantage, and hurts subsets most.** 5% noise lowers full-data SPARE from 88.0 ± 1.6 to 67.7 ± 4.3 WGA, about the level of plain ERM on the same noisy data (70.9 ± 6.9; the difference is within seed noise, and we have no clean-data ERM run at this setting). The 5% stratified subset falls from 89.6 ± 0.4 to 35.7 ± 3.8: a subset keeps the same 40% noise mass but spreads the minority's share over far fewer distinct clean examples. Removing the noise with an oracle restores 83.9 ± 6.9 (full data) and 90.2 ± 1.2 (5% subset).
2. **Standard noise filtering deletes the minority.** A DivideMix-style 2-component GMM on the ERM loss removes 98.9% of the noise and 100.0% of the true minority, because under a spurious correlation both are "high loss"; every run collapses to 0.0 WGA (default-p runs).
3. **The trajectory separates them, inside the minority clusters.** Late in ERM training (epochs 2–5), true minority examples are learned once the model picks up the digit shape, while flipped labels keep being predicted as their original class (their digit *and* colour both say "original class"). Our **persistence rule** removes an example only if it sits in one of SPARE's minority clusters and a single class *other than its label* keeps probability above 0.8 at every checkpoint in epochs [2, 5]. It uses only the observed labels and the model's outputs (no colour or group labels; an earlier version used the true colour, see `results/ext/train_superseded.jsonl`). It removes 69% of the noise and only 2.0% of the minority, cuts the noise mass from 41% to 19%, and raises WGA to 80.9 ± 0.1 (full data) and 70.6 ± 1.3 (5% subset, vs 36 without the filter). Without noise it costs little (85.4 ± 3.0 vs 88.0 ± 1.6).
4. **An adaptive threshold is not safe.** The GMM variant (same candidates, threshold fitted per class) removes more noise (91%) but also 21% of the minority on average, with large seed-to-seed swings (47.9 ± 36.3); without noise it still splits the minority into "fast" and "slow" learners and removes 68% of it, collapsing WGA to 6.0 ± 8.8. A filter must be able to say "there is no noise", and a mixture model always finds two components.
5. **EPIC does not help either** (default-p runs; seed 2 collapses to 0 because one class gets p = 2): EPIC + SPARE at 5% reaches 32.3 ± 28.0, with the same ~40% noise mass, since noise and minority are equally isolated in gradient space.

The remaining gap to the oracle (81 vs 84 on full data; 71 vs 90 at 5%) is consistent with the ~30% of noise the conservative rule leaves in (not tested directly).

# 6. E3: data selection for pruning

Test WGA (%) after global unstructured pruning of an ERM-trained LeNet (corr 0.95; dense WGA 67.9 ± 10.0), then fine-tuning with the mask fixed for one full-data epoch of SGD steps (best-validation-WGA checkpoint); 3 seed(s).

| Sparsity | Score | no fine-tuning | full data | full data + SPARE | random 5% | group-balanced 5% [ours] |
|---|---|---|---|---|---|---|
| 80% | magnitude | 72.9 ± 6.6 | 76.0 ± 4.1 | 84.9 ± 6.1 | 71.1 ± 4.8 | 84.6 ± 4.5 |
| 80% | SNIP, random batch | 40.9 ± 18.2 | 68.0 ± 3.0 | 75.6 ± 16.1 | 62.6 ± 9.2 | 77.3 ± 18.3 |
| 80% | SNIP, group-balanced batch [ours] | 56.8 ± 10.5 | 73.6 ± 6.4 | 80.8 ± 15.4 | 65.7 ± 1.6 | 80.3 ± 14.1 |
| 90% | magnitude | 65.2 ± 16.2 | 72.3 ± 2.5 | 81.8 ± 10.6 | 62.2 ± 5.3 | 80.4 ± 12.0 |
| 90% | SNIP, random batch | 14.6 ± 25.3 | 65.6 ± 9.4 | 65.9 ± 39.5 | 48.2 ± 10.0 | 65.0 ± 39.4 |
| 90% | SNIP, group-balanced batch [ours] | 2.6 ± 2.0 | 60.2 ± 4.0 | 68.7 ± 29.7 | 41.8 ± 4.6 | 69.5 ± 32.0 |
| 95% | magnitude | 48.5 ± 12.5 | 61.0 ± 11.7 | 69.2 ± 29.1 | 37.7 ± 13.1 | 69.1 ± 33.8 |
| 95% | SNIP, random batch | 0.2 ± 0.3 | 45.0 ± 4.7 | 57.3 ± 49.6 | 34.5 ± 16.4 | 57.0 ± 49.4 |
| 95% | SNIP, group-balanced batch [ours] | 2.3 ± 3.7 | 47.1 ± 16.1 | 58.0 ± 50.3 | 27.1 ± 19.9 | 57.5 ± 49.9 |


Test WGA (%) after global unstructured pruning of a SPARE-trained LeNet (corr 0.95; dense WGA 72.9 ± 25.3), then fine-tuning with the mask fixed for one full-data epoch of SGD steps (best-validation-WGA checkpoint); 3 seed(s).

| Sparsity | Score | no fine-tuning | full data | full data + SPARE | random 5% | group-balanced 5% [ours] |
|---|---|---|---|---|---|---|
| 80% | magnitude | 67.4 ± 26.4 | 74.4 ± 2.8 | 68.7 ± 32.9 | 75.3 ± 8.7 | 70.9 ± 31.2 |
| 80% | SNIP, random batch | 44.2 ± 12.6 | 73.3 ± 3.3 | 70.6 ± 33.7 | 68.7 ± 4.5 | 74.5 ± 28.5 |
| 80% | SNIP, group-balanced batch [ours] | 54.1 ± 19.5 | 71.2 ± 2.3 | 69.0 ± 32.9 | 73.4 ± 3.0 | 73.2 ± 26.7 |
| 90% | magnitude | 56.6 ± 32.9 | 74.4 ± 6.3 | 64.6 ± 39.7 | 74.9 ± 6.9 | 66.3 ± 40.9 |
| 90% | SNIP, random batch | 11.7 ± 18.4 | 60.4 ± 15.0 | 68.5 ± 33.1 | 57.5 ± 6.8 | 69.2 ± 32.9 |
| 90% | SNIP, group-balanced batch [ours] | 30.6 ± 21.1 | 68.1 ± 5.9 | 67.8 ± 31.3 | 58.5 ± 2.9 | 72.3 ± 31.5 |
| 95% | magnitude | 32.9 ± 29.2 | 59.7 ± 8.8 | 57.9 ± 50.3 | 66.2 ± 8.9 | 60.6 ± 52.5 |
| 95% | SNIP, random batch | 1.3 ± 2.3 | 47.7 ± 12.2 | 65.1 ± 44.3 | 41.4 ± 13.6 | 59.4 ± 51.5 |
| 95% | SNIP, group-balanced batch [ours] | 2.3 ± 4.0 | 43.5 ± 6.7 | 63.4 ± 42.6 | 36.6 ± 7.4 | 60.3 ± 42.4 |


![WGA right after global unstructured pruning, by pruning score. Dotted: dense model.](../figures/ext/e3_prune_wga.png){width=92%}

![WGA after fine-tuning the 90%-sparse network on different data (bars: mean of 3 seeds; dots: individual seeds, seed 2 hollow; seed 2's SPARE clusters are impure, see finding 4).](../figures/ext/e3_finetune_sets.png){width=92%}

**Findings.**

1. **Data-dependent scores hurt WGA most.** Before fine-tuning, magnitude pruning at 90% sparsity keeps 65.2 ± 16.2 WGA on the ERM model, while SNIP drops to 14.6 ± 25.3 with a random calibration batch. SNIP keeps the weights that matter for the loss *on the calibration batch*, and at correlation 0.95 a random batch is about 95% majority-group examples, so it keeps the colour pathway.
2. **A group-balanced calibration batch helps only partly.** Drawing the batch equally from SPARE's clusters (no group labels) is better on average for SNIP at 80% sparsity on both models (56.8 ± 10.5 vs 40.9 ± 18.2 on ERM) and at 90% on the SPARE model (30.6 ± 21.1 vs 11.7 ± 18.4), all within the seed spread, but hurts at 90% on the ERM model (2.6 ± 2.0 vs 14.6 ± 25.3), and neither variant comes close to magnitude pruning. The negative result is informative: the problem is not only *which* examples score the weights.
3. **The fine-tuning set matters, but group-aware fine-tuning inherits SPARE's fragility.** After 90% magnitude pruning of the ERM model (3 seeds), fine-tuning on a **group-balanced 5% subset** (stratified over SPARE clusters, SPARE weights) gives 80.4 ± 12.0 WGA, on par with full data + SPARE (81.8 ± 10.6) and above plain fine-tuning on all data (72.3 ± 2.5) or on a random 5% subset (62.2 ± 5.3). After SNIP pruning the picture is weaker: with a random calibration batch the balanced 5% subset gives 65.0 ± 39.4 vs 65.6 ± 9.4 for plain full-data fine-tuning, because on seed 2 every SPARE-weighted fine-tuning set fails (finding 4). On seeds 0–1 alone (a sensitivity check, not the headline) the balanced subset reaches 87.3 (magnitude), 87.7 (SNIP random) and 87.9 (SNIP balanced). What helps is the debiased fine-tuning data, and 5% of it, chosen per inferred group, does as well as all of it — when the inferred groups are right.
4. **Seed 2 fails for a data reason.** On seed 2 every SPARE-weighted pipeline fails (dense SPARE 43.8 WGA vs 87.7 and 87.4), because its 1-epoch clusters are impure and one class gets SPARE power p = 2, the same fragility as in E1 (see the per-seed table below).

Test WGA (%) per seed at 90% sparsity.

| Base | Score | Fine-tuning | seed 0 | seed 1 | seed 2 |
|---|---|---|---|---|---|
| ERM | magnitude | no fine-tuning | 47.9 | 79.8 | 67.8 |
| ERM | magnitude | full data | 75.1 | 70.3 | 71.3 |
| ERM | magnitude | full data + SPARE | 88.9 | 86.9 | 69.6 |
| ERM | magnitude | random 5% | 57.4 | 67.9 | 61.3 |
| ERM | magnitude | group-balanced 5% [ours] | 85.4 | 89.2 | 66.7 |
| ERM | SNIP, random batch | no fine-tuning | 0.0 | 43.7 | 0.0 |
| ERM | SNIP, random batch | full data | 54.9 | 72.5 | 69.3 |
| ERM | SNIP, random batch | full data + SPARE | 88.4 | 89.0 | 20.3 |
| ERM | SNIP, random batch | random 5% | 37.7 | 57.6 | 49.3 |
| ERM | SNIP, random batch | group-balanced 5% [ours] | 84.1 | 91.2 | 19.6 |
| ERM | SNIP, group-balanced batch [ours] | no fine-tuning | 2.4 | 0.8 | 4.8 |
| ERM | SNIP, group-balanced batch [ours] | full data | 57.2 | 58.7 | 64.7 |
| ERM | SNIP, group-balanced batch [ours] | full data + SPARE | 81.8 | 89.7 | 34.7 |
| ERM | SNIP, group-balanced batch [ours] | random 5% | 37.5 | 46.6 | 41.4 |
| ERM | SNIP, group-balanced batch [ours] | group-balanced 5% [ours] | 85.1 | 90.7 | 32.8 |
| SPARE | magnitude | no fine-tuning | 79.3 | 71.6 | 18.8 |
| SPARE | magnitude | full data | 77.8 | 78.3 | 67.1 |
| SPARE | magnitude | full data + SPARE | 87.4 | 87.7 | 18.8 |
| SPARE | magnitude | random 5% | 77.3 | 80.4 | 67.1 |
| SPARE | magnitude | group-balanced 5% [ours] | 88.2 | 91.7 | 19.1 |
| SPARE | SNIP, random batch | no fine-tuning | 2.2 | 0.0 | 33.0 |
| SPARE | SNIP, random batch | full data | 49.7 | 77.5 | 54.0 |
| SPARE | SNIP, random batch | full data + SPARE | 86.1 | 89.2 | 30.3 |
| SPARE | SNIP, random batch | random 5% | 50.3 | 63.7 | 58.4 |
| SPARE | SNIP, random batch | group-balanced 5% [ours] | 83.7 | 92.4 | 31.5 |
| SPARE | SNIP, group-balanced batch [ours] | no fine-tuning | 49.7 | 8.0 | 34.0 |
| SPARE | SNIP, group-balanced batch [ours] | full data | 65.5 | 64.0 | 74.9 |
| SPARE | SNIP, group-balanced batch [ours] | full data + SPARE | 83.2 | 88.5 | 31.8 |
| SPARE | SNIP, group-balanced batch [ours] | random 5% | 58.3 | 55.7 | 61.5 |
| SPARE | SNIP, group-balanced batch [ours] | group-balanced 5% [ours] | 88.9 | 91.9 | 35.9 |


# 7. What we learned and next steps

* **Group inference is the weak link of every group-aware method we tried**: the right snapshot (E1), the right power rule (E1, E3 seed 2) and clean labels (E2) each move WGA by 20–50 points, more than the choice between facility location and random sampling inside a cell (Task A).
* **Trajectories are a cheap, label-free fix for the first one**, and a small proxy gets most of the way, as S2L suggests for LLM fine-tuning.
* **"Hard example" heuristics conflict with group robustness.** Loss-based noise filters, EPIC's isolation filter and SNIP's loss-based saliency all treat the minority as suspicious or unimportant; restricting them to inferred minority clusters, or balancing their data over clusters, is a general recipe.

*Planned (before the Dec 11 report):* trajectories with p chosen by silhouette on the *snapshot* instead of fixing it; noise at 1–10% and at correlation 0.99; a CRUST-style filter (gradient medoids inside each minority cell); iterative magnitude pruning with rewinding (lecture 12) fine-tuned on the balanced subset; 5 seeds for the headline rows.

# 8. Limitations

(i) One synthetic dataset with a colour shortcut that a LeNet learns within an epoch. (ii) 3 seeds; several rows have large spread because one seed's group inference fails; we report per-seed numbers where this matters. (iii) The persistence threshold τ = 0.8 and the epoch window [2, 5] for the noise filters were chosen from a small sweep on seeds 0–1 *with* the noise labels visible (the sweep is not in the repository), and all three seeds share the same noise draw (the flipped examples are identical; seeds change only model initialisation and sampling), so seed 2 is not a held-out test of the threshold; the GMM variant has no tuned threshold. (iv) Fixing p = 1 is a design change to SPARE, motivated by these results, not a tuned hyper-parameter. (v) Pruning uses the dense model's final weights (not the best validation checkpoint) and fine-tunes for one epoch; "random 5%" in E3 is class-stratified random; E3 uses SPARE's default power rule (not p = 1), which is why seed 2 fails there; CPU timing only, with concurrent jobs. (vi) Symmetric label noise; real annotation noise is class- and feature-dependent.

*Reproducibility.* Setup and the full command sequence are in `README.md`. All numbers are filled from `results/ext/*.jsonl` by `analysis/ext_analysis.py` and `analysis/build_ext_report.py`. Code: `experiments/ext_common.py` (trajectories, grouping, noise filters), `ext_traj_purity.py`, `ext_train.py`, `ext_prune.py`; job lists `experiments/ext_train_jobs*.txt`.

*Contribution.* Lucy Xu designed and ran the extensions in this document (E1–E3), building on the Task A pipeline and on teammates' pruning (Dylan Louie, Lavin Ma) and federated SPARE (Neo Mao) work.
