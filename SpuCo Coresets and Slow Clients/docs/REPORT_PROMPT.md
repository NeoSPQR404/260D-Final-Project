I'm Xiaomeng Xu, responsible for "SpuCo Coresets and Slow Clients" (Method 3: data selection under spurious correlations) in our CS 260D team project. Work ONLY in the folder "SpuCo Coresets and Slow Clients/". Never add Claude as a co-author in commits. Don't ask me questions; decide and keep going until done. Write long files in several smaller pieces (long single outputs get cut off).

## Step 0: Git
git checkout main && git pull; merge branch `data_selection_finalize` into main (--no-ff; it only touches our folder); push main; for report work just push to main is fine, but only under our folder.

## Step 1: Read the context
- Requirements: problem + related work; method + hypothesis (why it should work); experiments; analysis (explain failures); next steps; each member's contribution at the end. Negative results are fine; depth and soundness matter.
- Team slides: ~/Desktop/SpuriousCorrelation_Presentation (2).pdf
- Teammates' latest report (our Method 3 section is empty; match its notation and style): ~/Desktop/Minimizing the Effects of Spurious Correlations_ Can Federated Learning, Pruning Help_.pdf. Method 1 = async FL (Neo Mao), Method 2 = pruning (Dylan Louie, Lavin Ma). Team hypothesis for us: "subset selection improves WGA by filtering redundant majority examples". Team abstract: label-free group inference is the bottleneck in Methods 1 and 3.
- Lectures 6–10: ~/Desktop/course/260d/lec/lec6.pdf … lec10.pdf (submodularity, greedy (1−1/e), matroids, GreeDi, CRAIG, EL2N, CRUST, EPIC, SPARE).
- Our folder: README.md, docs/TASKS_final_report.md, reports/*.md (taskA_summary, taskB_extended_summary, extensions_summary), reports/tables/*.md, analysis/, experiments/, selection/methods.py, spare.py, fl/simulator.py, and ALL results/**/*.jsonl. Cover ALL our work (Task A coresets, Task B slow clients, E1 trajectories, E2 label noise, E3 pruning), not just the newest runs.

## Step 2: What the newest experiments (commit 74ec31c) added
- results/taskA/train.jsonl: budget sweep (1–20%, corr 0.99 and 0.95); 5 seeds for corr 0.99 / 5%; ablations `strat_random_equal_unw` and `gcfl_equal_unw` (quota only, uniform weights: tests "selection alone debiases") and `gcfl_equal_cellunif` (GC-FL picks with stratified weights: selection vs weights). central_refs: ERM/SPARE seeds 3–4 at 0.99.
- results/taskA/diagnostics.jsonl + epic_filter.jsonl, tag `final_w1`: coverage/mass diagnostics in the training setting (1-epoch warm-up, corr 0.99 and 0.95, 5 seeds, budgets 1–20%).
- results/ext/train_final.jsonl: tag `e1psnap` (SPARE power from the 1-epoch snapshot: did NOT fix instability; TinyNet collapses on 2 seeds, LeNet seed 2 ~50 → the power rule is the fragile part); tag `e2heldout` (held-out test of the `traj_persist` noise filter: works at 2% noise, barely helps at 10%, and at corr 0.99 it deletes the whole minority → 0 WGA; also `snap@1` default-power rows); tag `e2final` (new filter `spare_disagree`, incl. NEW held-out setting corr 0.97 / 3% noise).
- results/ext/filter_diag.jsonl: noise/minority removal per filter + per-epoch disagreement of the SPARE-debiased model (early-learning vs memorisation trade-off).
- results/taskB/aligned.jsonl: 3rd seed for key slow-client rows + new "+fewer local steps (slow), scaled + cache".
- results/taskB/fedspare_timing.jsonl: federated SPARE minority recall vs spare_time (1–20), snapshot vs trajectory features, minority clients slow vs majority clients slow (`inference fast-slow …`). Finding so far: with minority on slow clients the groups stay recoverable at t = 2–20 (the bottleneck there is update imbalance, not inference).
- Honesty notes: `traj_persist`'s threshold was tuned on seeds 0–1 at 5% noise; `spare_disagree` was designed AFTER seeing the held-out failure, so only corr 0.97 / 3% is truly held out for it. All runs are on CPU (torch 2.15, M3 Pro, 2 threads/process); MPS crashes with torch 2.15 on macOS 14 (benchmarked; record in the report). A rerun of an old row reproduced it exactly (WGA 80.856).

## Step 3: Review first (act as a critical reviewer)
Check code correctness (selection/methods.py, spare.py, experiments/ext_common.py noise filters, fl/simulator.py trajectory fed-SPARE, cache keys incl. noise_seed), leakage of group labels into label-free methods, fair comparisons (same steps, same model selection), seed counts. Fix real bugs; rerun affected rows if cheap; otherwise state the limitation.

## Step 4: Generator (no hand-typed numbers)
`analysis/fp_common.py` already exists (helpers jl/pm/put/tex_table/write_macros; validated palette). Write `analysis/final_paper.py` (split into several modules if long) that reads results/ and writes reports/final/gen/*.tex tables, gen/macros.tex (`\num{key}`) and reports/final/figs/*.pdf. Figures: WGA vs budget (0.99 and 0.95 panels), coverage-vs-WGA scatter, E1 recall vs warm-up, filter removal rates. Each figure gets a legend, marker shapes and a matching table.

## Step 5: The paper (reports/final/paper.tex → paper.pdf, xelatex)
Paper-style, ~8 pages + appendix, written so it can slot in as Method 3 of the team report. Suggested storyline:
1. Problem: course data-selection methods are group-blind; under spurious correlations the minority is neither "representative" (coresets) nor "clean-looking" (robust filters).
2. Hypotheses: H1 group-blind selection fails two ways: CRAIG keeps minority points but its weights restore the bias (mass); EPIC/EL2N-easy delete them (coverage). H2 a partition-matroid quota over label-free SPARE clusters gives coverage + mass and matches full-data SPARE at 2–5% (does the quota alone debias? → unweighted ablation). H3 the quota is only as good as group inference: warm-up timing, SPARE's power rule, label noise impersonating the minority.
3. Method + small theory: coverage–mass decomposition; why CRAIG weights preserve group proportions; why EPIC's isolation rule drops minority; per-cell facility location is separable → per-cell greedy keeps (1−1/e); trajectory grouping; the noise filters; client-side policies in async FL (GreeDi-like local selection).
4. Experiments + analysis: diagnostics; main table (0.99/5%, 5 seeds; 0.95/2%); budget sweep; ablations; E1; E2 incl. held-out failures and why; FL transfer (slow clients: fewer local steps beat coresets because selection costs time; fed-SPARE timing); E3 as one short bridge paragraph to Method 2 (inferred groups vs their true-label balanced fine-tuning), details in the appendix.
5. Hypothesis verdict table; limitations; next steps (real datasets such as Waterbirds/CelebA, a noise filter for the noise≈minority regime, power-rule-free SPARE, communication cost in FL, more seeds).
6. Contributions: "Xiaomeng Xu: all of Method 3 — design, implementation, experiments, analysis and writing." Plus a one-line AI-assistance statement consistent with the team report's.
Then update README.md (point to reports/final/paper.pdf), commit (only files under our folder) and push to main. Finally tell me in a few lines what the report concludes and anything I should check.
