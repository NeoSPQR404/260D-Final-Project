# Data-selection extensions (branch `data-selection-extensions`)

Builds on Task A (`reports/taskA_summary.md`): a per-inferred-group budget (stratified random / GC-FL)
keeps WGA near full-data SPARE with 2-5% of the data, **but only when SPARE's clusters are pure**
(1-epoch warm-up). With a 5-epoch warm-up, minority recall falls to 24% and GC-FL at 2% falls from
~82 to 15-55 WGA. Three extensions, each tied to the lectures and to teammates' parts:

## E1. Trajectory group inference (S2L, lecture 11 slides 29-31)
S2L clusters *loss trajectories* of a small proxy model, because examples with similar trajectories
have similar gradients. Question: does clustering the early-training **trajectory** (softmax or loss at
several checkpoints) instead of one snapshot make group inference robust to the warm-up length, and
can a much smaller proxy model (S2L "small to large") supply it more cheaply?
- Diagnostics: purity / minority recall for snapshot@{0.25..5 ep} vs trajectory windows, LeNet vs TinyNet proxy.
- Training: GC-FL / stratified random at 2% (corr 0.95) with trajectory clusters, vs the snapshot@5ep failure.

## E2. Minority or mislabeled? (CRUST / EPIC, lecture 11)
A majority example whose label is flipped carries the colour of its *original* class, so it lands in a
(label != colour) cell exactly like a true minority example. SPARE upsamples it; EPIC drops both.
- Diagnostics with label noise eta in {0, 2%, 5%}: share of SPARE-upweighted mass that is noise; what EPIC drops.
- Fix candidates: drop examples whose loss stays high under a *debiased* (SPARE-trained) proxy; and CRUST-style
  medoids inside each cell. Train full-data SPARE, strat/GC-FL with and without cleaning.

## E3. Data selection for pruning (lecture 12; Dylan/Lavin's pruning part)
SNIP scores weights with a data batch (|theta * dL/dtheta|); fine-tuning after pruning also needs data.
- Calibration batch for SNIP: random vs group-balanced (inferred clusters) at sparsity 50-95%.
- Fine-tuning after magnitude/SNIP pruning on a 5% stratified+SPARE subset vs random 5% vs full data.

All numbers come from `results/ext/*.jsonl` via scripts; seeds >= 3 where affordable.
