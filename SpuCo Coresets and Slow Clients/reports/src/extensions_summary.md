---
title: "Making Group-Aware Data Selection Robust: Trajectories, Label Noise and Pruning"
subtitle: "CS 260D final project — data-selection extensions (follow-up to Task A) · preliminary results"
---

*Task A showed that giving each SPARE-inferred group its own budget keeps worst-group accuracy (WGA) close to full-data SPARE with 2–5% of the data, but only when the inferred groups are clean. Here we stress that pipeline in three ways the lectures suggest. (E1) Inferring groups from a training **trajectory**, as S2L does with loss trajectories, removes the need to pick SPARE's warm-up epoch, and a 48× smaller proxy model also works. (E2) **Label noise impersonates minority groups**: SPARE upsamples flipped labels as if they were minority examples, and standard loss-based noise filters delete the real minority; a trajectory rule applied only inside the minority clusters recovers part of the loss. (E3) In **pruning**, the data used for fine-tuning matters more than the data used to score weights: a group-balanced 5% subset restores WGA after 90% sparsity, while a random 5% subset or the full data does not.*

# 1. Motivation

Task A (`reports/taskA_summary.pdf`) found that for data selection under a spurious correlation, the *weights* decide how much the minority counts, and a per-inferred-group budget (stratified random, or facility location inside each cell: GC-FL) decides how many distinct minority examples carry that weight. Everything rests on SPARE's group inference: k-means on the softmax outputs of an early model. Three questions follow from the course material.

* **Which snapshot?** SPARE clusters one early checkpoint. If the warm-up is too long, the model starts learning the digit shape, minority outputs move toward the majority, and the clusters merge (Task A: GC-FL at 2% fell from about 82 to 15–55 WGA with a 5-epoch warm-up). S2L (lecture 11) clusters *loss trajectories* of a small proxy model because examples with similar trajectories have similar gradients. Does a trajectory make group inference robust to the warm-up length, and can a small proxy provide it?
* **Minority or mislabeled?** CRUST and EPIC (lecture 11) treat isolated gradients as noise or poison. On SpuCoMNIST, a majority example whose label is flipped keeps the colour of its *original* class, so it lands in exactly the same (label ≠ colour) cell as a true minority example. Does SPARE then upsample noise, and can noise be removed without removing the minority?
* **Data for pruning.** Pruning at initialization (SNIP, lecture 12) scores weights by |θ · ∂L/∂θ| on a batch of data, and pruned networks are then fine-tuned on data. Both steps are data selection. Does a group-balanced batch preserve WGA better than a random one (the question behind our teammates' pruning study)?

# 2. Related work

*Group inference.* SPARE (Yang et al., AISTATS'24) clusters early outputs per class and upsamples small clusters by 1/|cluster|^p, with p = 2 when the class's silhouette score is below 0.9; JTT (Liu et al., ICML'21) upweights examples an early ERM model misclassifies. *Trajectories.* S2L (Yang et al., NeurIPS'24) clusters loss trajectories of a small proxy model to select data for a large model; dataset cartography and forgetting statistics (Swayamdipta et al., 2020; Toneva et al., ICLR'19) also use per-example training dynamics. *Noisy labels.* CRUST (Mirzasoleiman et al., NeurIPS'20) selects medoids in gradient space; DivideMix (Li et al., ICLR'20) fits a 2-component Gaussian mixture to per-example losses and treats the high-loss component as noisy; EPIC (Yang et al., ICML'23) drops isolated points. All of these treat "hard to fit" as "suspicious", which is exactly what a minority example is under a spurious correlation. *Pruning.* SNIP (Lee et al., ICLR'19) and GraSP score weights with data at initialization; lottery-ticket rewinding and fine-tuning (Frankle & Carbin, 2019; Renda et al., 2020) retrain the pruned network. Hooker et al. (2020) show that pruning hurts under-represented classes most. **Gap:** we know of no work that (i) uses trajectories for *label-free group inference*, (ii) studies how label noise interacts with group-inference reweighting, or (iii) treats SNIP's calibration batch and the fine-tuning set as group-aware data selection.

# 3. Setup

SpuCoMNIST (5 digit-pair classes × 5 background colours = 25 groups, large colour patch), LeNet, SGD (lr 0.01, momentum 0.9, weight decay 5·10⁻⁴, batch 64), as in Task A. **Trajectories:** ERM on the full training set for 5 epochs with 4 checkpoints per epoch, storing every example's softmax output and loss; proxies are LeNet ({{n0:params_lenet}} parameters) and a TinyNet with one strided convolution ({{n0:params_tiny}} parameters, 48× smaller). **Group inference:** SPARE's per-class k-means with k ∈ [2, 5] chosen by silhouette, on (a) one snapshot, (b) the concatenated softmax outputs over a window of checkpoints ("trajectory"), or (c) the log-loss trajectory. **Training:** the Task A equal-step protocol (every run takes the SGD steps of 20 full-data epochs), test metrics at the best validation-WGA checkpoint, 3 seeds. Group labels are used only for model selection, diagnostics and oracle rows. **Label noise:** a fixed random 5% of training labels are flipped to a uniformly random other class (validation and test stay clean). **Pruning:** a dense LeNet trained 20 epochs (ERM or SPARE), global unstructured pruning of all conv/linear weights, then fine-tuning with the mask fixed for one full-data epoch of SGD steps, keeping the best validation-WGA checkpoint.

# 4. E1: trajectories make group inference robust to the warm-up length

{{table:ext_purity}}

![Minority recall of SPARE's clusters vs the warm-up length at which the snapshot is taken (solid), and with the 0–5 epoch trajectory (dashed). 3 seeds.](../figures/ext/e1_recall_vs_warmup.png){width=92%}

At correlation 0.95, a LeNet snapshot recovers the minority groups only very early: minority recall is {{n:rec_lenet_0.95_snap@1}}% at 1 epoch, {{n:rec_lenet_0.95_snap@3}}% at 3 and {{n:rec_lenet_0.95_snap@5}}% at 5 epochs, because ERM learns the digit shape and minority outputs move toward their class. Clustering the **trajectory over the same 5 epochs keeps {{n:rec_lenet_0.95_traj@0-5}}%**: the early checkpoints, where groups are separated by colour, stay in the features. A window that *skips* the first epoch (1–5 ep) drops to {{n:rec_lenet_0.95_traj@1-5}}%, so the gain comes from keeping the early phase, not from averaging. The TinyNet proxy learns the shape more slowly, so its snapshots degrade less ({{n:rec_tiny_0.95_snap@5}}% at 5 epochs) and its trajectory reaches {{n:rec_tiny_0.95_traj@0-5}}%. The loss trajectory alone also separates minority from majority ({{n:rec_lenet_0.95_loss@0-5}}%), but silhouette then picks k = 2 per class, merging the four minority colours of a class into one cluster. At correlation 0.99 every variant works, because the colour dominates for all 5 epochs.

**Training on the selected subsets (2% budget, corr 0.95).**

{{table:ext_e1_train}}

![WGA of 2% subsets selected with each group inference (SPARE power fixed to p = 1), mean ± std over 3 seeds.](../figures/ext/e1_wga_by_grouping.png){width=85%}

*A hidden confound.* With SPARE's default rule, trajectory grouping was unstable (stratified random {{pm:e1_traj@0-5_lenet_strat_random_equal}}, TinyNet trajectory {{pm:e1_traj@0-5_tiny_strat_random_equal}}). The cause is the weighting, not the grouping: concatenated trajectories have lower silhouette scores (0.88–0.93, vs mostly 0.96–0.99 for a 1-epoch snapshot), so some classes fall below SPARE's 0.9 threshold and get power p = 2, which upsamples their minority clusters quadratically and drowns the majority of that class. Fixing p = 1 for every grouping isolates the effect of the clusters:

* the **trajectory recovers the tuned warm-up without tuning it**: stratified random {{pm:e1_traj@0-5|p1_lenet_strat_random_equal}} and GC-FL {{pm:e1_traj@0-5|p1_lenet_gcfl_equal}} vs {{pm:e1_snap@1|p1_lenet_strat_random_equal}} and {{pm:e1_snap@1|p1_lenet_gcfl_equal}} with the 1-epoch snapshot, against {{pm:e1_snap@5|p1_lenet_strat_random_equal}} and {{pm:e1_snap@5|p1_lenet_gcfl_equal}} with the 5-epoch snapshot;
* **a 48× smaller proxy suffices** (S2L's "small to large"): TinyNet trajectories give {{pm:e1_traj@0-5|p1_tiny_strat_random_equal}} (stratified random) and {{pm:e1_traj@0-5|p1_tiny_gcfl_equal}} (GC-FL) when the LeNet is trained on the subsets. On our CPU the proxy's 5-epoch trajectory took {{n0:traj_time_tiny}} s vs {{n0:traj_time_lenet}} s for LeNet; the 48× parameter saving shows up only as 2× in time because data loading and evaluation dominate at this scale;
* the SPARE power rule is itself a fragility: even the 1-epoch snapshot loses WGA with the default rule ({{pm:e1_snap@1_lenet_strat_random_equal}} vs {{pm:e1_snap@1|p1_lenet_strat_random_equal}} with p = 1), because one seed's class falls just below the threshold.

# 5. E2: label noise impersonates minority groups

{{table:ext_noise_clusters}}

Whatever the grouping, about {{n0:noisein_0.95_0.05_lenet_snap@1}}% of flipped labels land in SPARE's minority clusters, and at 5% noise they make up {{n0:noiseshare_0.95_0.05_lenet_snap@1}}% of those clusters, so SPARE spends {{n0:e2p1_0.05_1.0_full_spare_none_nmass}}% of its sampling weight on wrong labels. Worse, a flipped example *looks like a majority example of its original class* (that class's digit on that class's colour) but carries another label; upsampling it teaches the model to mislabel the majority.

**Training with 5% label noise (SPARE power p = 1, as motivated by E1).**

{{table:ext_e2_train_eta0.05_p1}}

{{table:ext_e2_train_eta0.0_p1}}

![WGA with 5% label noise by noise filter (p = 1, mean ± std over 3 seeds).](../figures/ext/e2_wga_by_filter_p1.png){width=85%}

**Findings.**

1. **Noise hurts SPARE more than ERM, and subsets most.** 5% noise lowers full-data SPARE from {{pm:e2p1_0.0_1.0_full_spare_none}} to {{pm:e2p1_0.05_1.0_full_spare_none}} WGA, slightly *below* plain ERM on the same noisy data ({{pm:e2_0.05_1.0_full_erm_none}}). The 5% stratified subset falls from {{pm:e2p1_0.0_0.05_strat_random_equal_none}} to {{pm:e2p1_0.05_0.05_strat_random_equal_none}}: a subset keeps the same 40% noise mass but spreads the minority's share over far fewer distinct clean examples. Removing the noise with an oracle restores {{pm:e2p1_0.05_1.0_full_spare_oracle}} (full data) and {{pm:e2p1_0.05_0.05_strat_random_equal_oracle}} (5% subset).
2. **Standard noise filtering deletes the minority.** A DivideMix-style 2-component GMM on the ERM loss removes {{n:e2_0.05_1.0_full_spare_gmm_erm_noiserm}}% of the noise and {{n:e2_0.05_1.0_full_spare_gmm_erm_minrm}}% of the true minority, because under a spurious correlation both are "high loss"; every run collapses to {{n:e2_0.05_1.0_full_spare_gmm_erm}} WGA (default-p runs).
3. **The trajectory separates them, inside the minority clusters.** Late in ERM training (epochs 2–5), true minority examples are learned once the model picks up the digit shape, while flipped labels keep being predicted as their colour class (their digit *and* colour both say "original class"). Our **persistence rule** removes an example only if it sits in one of SPARE's minority clusters and the probability of its colour class stays above 0.8 at every checkpoint in epochs (2, 5]. It removes {{n0:e2p1_0.05_1.0_full_spare_traj_persist_noiserm}}% of the noise and only {{n:e2p1_0.05_1.0_full_spare_traj_persist_minrm}}% of the minority, cuts the noise mass from {{n0:e2p1_0.05_1.0_full_spare_none_nmass}}% to {{n0:e2p1_0.05_1.0_full_spare_traj_persist_nmass}}%, and raises WGA to {{pm:e2p1_0.05_1.0_full_spare_traj_persist}} (full data) and {{pm:e2p1_0.05_0.05_strat_random_equal_traj_persist}} (5% subset, +{{n0:e2p1_0.05_0.05_strat_random_equal_traj_persist}} vs {{n0:e2p1_0.05_0.05_strat_random_equal_none}}). Without noise it costs little ({{pm:e2p1_0.0_1.0_full_spare_traj_persist}} vs {{pm:e2p1_0.0_1.0_full_spare_none}}).
4. **An adaptive threshold is not safe.** The GMM variant (same candidates, threshold fitted per class) removes more noise ({{n0:e2p1_0.05_1.0_full_spare_traj_gmm_noiserm}}%) but also {{n0:e2p1_0.05_1.0_full_spare_traj_gmm_minrm}}% of the minority on average, with large seed-to-seed swings ({{pm:e2p1_0.05_1.0_full_spare_traj_gmm}}); without noise it still splits the minority into "fast" and "slow" learners and removes {{n0:e2p1_0.0_1.0_full_spare_traj_gmm_minrm}}% of it, collapsing WGA to {{pm:e2p1_0.0_1.0_full_spare_traj_gmm}}. A filter must be able to say "there is no noise", and a mixture model always finds two components.
5. **EPIC does not help either** (default-p runs): EPIC + SPARE at 5% reaches {{pm:e2_0.05_0.05_epic+spare_none}}, with the same ~40% noise mass, since noise and minority are equally isolated in gradient space.

The remaining gap to the oracle ({{n0:e2p1_0.05_1.0_full_spare_traj_persist}} vs {{n0:e2p1_0.05_1.0_full_spare_oracle}} on full data; {{n0:e2p1_0.05_0.05_strat_random_equal_traj_persist}} vs {{n0:e2p1_0.05_0.05_strat_random_equal_oracle}} at 5%) is the ~30% of noise the conservative rule leaves in.

# 6. E3: data selection for pruning

{{table:ext_prune_erm}}

{{table:ext_prune_spare}}

![WGA right after global unstructured pruning, by pruning score. Dotted: dense model.](../figures/ext/e3_prune_wga.png){width=92%}

![WGA after fine-tuning the 90%-sparse network on different data (seeds 0–1; seed 2's SPARE clusters are impure, see text).](../figures/ext/e3_finetune_sets.png){width=92%}

**Findings.**

1. **Data-dependent scores hurt WGA most.** Before fine-tuning, magnitude pruning at 90% sparsity keeps {{pm:prune_erm_0.9_magnitude_none}} WGA on the ERM model, while SNIP drops to {{pm:prune_erm_0.9_snip_random_none}} with a random calibration batch. SNIP keeps the weights that matter for the loss *on the calibration batch*, and at correlation 0.95 a random batch is about 95% majority-group examples, so it keeps the colour pathway.
2. **A group-balanced calibration batch helps only partly.** Drawing the batch equally from SPARE's clusters (no group labels) helps SNIP at 80% sparsity on both models ({{pm:prune_erm_0.8_snip_balanced_none}} vs {{pm:prune_erm_0.8_snip_random_none}} on ERM) and at 90% on the SPARE model ({{pm:prune_spare_0.9_snip_balanced_none}} vs {{pm:prune_spare_0.9_snip_random_none}}), but hurts at 90% on the ERM model ({{pm:prune_erm_0.9_snip_balanced_none}} vs {{pm:prune_erm_0.9_snip_random_none}}), and neither variant comes close to magnitude pruning. The negative result is informative: the problem is not only *which* examples score the weights.
3. **The fine-tuning set matters more than the score.** After 90% pruning (seeds 0–1), fine-tuning on a **group-balanced 5% subset** (stratified over SPARE clusters, SPARE weights) restores WGA to {{n:prune90s01_erm_magnitude_strat5}} (ERM model, magnitude), {{n:prune90s01_erm_snip_random_strat5}} (SNIP random) and {{n:prune90s01_erm_snip_balanced_strat5}} (SNIP balanced), on par with full data + SPARE ({{n:prune90s01_erm_magnitude_full_spare}}) and far above plain fine-tuning on all data ({{n:prune90s01_erm_magnitude_full}}) or on a random 5% subset ({{n:prune90s01_erm_magnitude_rand5}}). Pruned *ERM* models end up above the dense ERM model ({{n:prune_dense_erm}}): what helps is the debiased fine-tuning data, not the pruning. This matches our teammates' observation that SPARE-style fine-tuning recovers WGA after pruning, and shows that 5% of the data, chosen per inferred group, is enough.
4. **Seed 2 fails for a data reason.** On seed 2 every SPARE-weighted pipeline fails (dense SPARE {{n:prune_dense_spare_s2}} WGA vs {{n:prune_dense_spare_s0}} and {{n:prune_dense_spare_s1}}), because its 1-epoch clusters are impure and one class gets SPARE power p = 2, the same fragility as in E1 (see the per-seed table below).

{{table:ext_prune_seeds90}}

# 7. What we learned and next steps

* **Group inference is the weak link of every group-aware method we tried**: the right snapshot (E1), the right power rule (E1, E3 seed 2) and clean labels (E2) each move WGA by 20–50 points, more than the choice between facility location and random sampling inside a cell (Task A).
* **Trajectories are a cheap, label-free fix for the first one**, and a small proxy is enough, as S2L suggests for LLM fine-tuning.
* **"Hard example" heuristics conflict with group robustness.** Loss-based noise filters, EPIC's isolation filter and SNIP's loss-based saliency all treat the minority as suspicious or unimportant; restricting them to inferred minority clusters, or balancing their data over clusters, is a general recipe.

*Planned (before the Dec 11 report):* trajectories with p chosen by silhouette on the *snapshot* instead of fixing it; noise at 1–10% and at correlation 0.99; a CRUST-style filter (gradient medoids inside each minority cell); iterative magnitude pruning with rewinding (lecture 12) fine-tuned on the balanced subset; 5 seeds for the headline rows.

# 8. Limitations

(i) One synthetic dataset with a colour shortcut that a LeNet learns within an epoch. (ii) 3 seeds; several rows have large spread because one seed's group inference fails; we report per-seed numbers where this matters. (iii) The persistence threshold τ = 0.8 and the epoch window (2, 5] for the noise filters were chosen from a small sweep on seeds 0–1 *with* the noise labels visible; the GMM variant has no tuned threshold. (iv) Fixing p = 1 is a design change to SPARE, motivated by these results, not a tuned hyper-parameter. (v) Pruning uses the dense model's final weights (not the best validation checkpoint) and fine-tunes for one epoch; CPU timing only. (vi) Symmetric label noise; real annotation noise is class- and feature-dependent.

*Reproducibility.* All numbers are filled from `results/ext/*.jsonl` by `analysis/ext_analysis.py` and `analysis/build_ext_report.py`. Code: `experiments/ext_common.py` (trajectories, grouping, noise filters), `ext_traj_purity.py`, `ext_train.py`, `ext_prune.py`; job lists `experiments/ext_train_jobs*.txt`.

*Contribution.* Lucy Xu designed and ran the extensions in this document (E1–E3), building on the Task A pipeline and on teammates' pruning (Dylan Louie, Lavin Ma) and federated SPARE (Neo Mao) work.
