---
title: "Data Selection, Shortcuts and Slow Devices: Where We Stand"
subtitle: "CS 260D project · one-page update for the group · preliminary (2–3 seeds, toy dataset)"
---

**Background.** Models love shortcuts. In our dataset (coloured MNIST), 95–99% of each digit class appears on its "own" background colour, so a model can score well by looking at the *colour* instead of the *digit*. It then fails on the rare images that break the pattern, e.g. a "0" on a blue background (the **minority groups**). We measure this with **worst-group accuracy (WGA)**: the accuracy on the hardest group, like judging a class by its weakest student. **SPARE** is an existing fix: early in training the model only sees colour, so clustering its outputs finds the rare examples without any labels, and we show them more often.

**Task A: does shrinking the dataset throw the rare examples away?** To train faster, people keep only a small "summary" of the data (a *coreset*). We tested popular ways of picking 5% of the data and asked what happens to the minority.

- **CRAIG** (classic coreset) does pick the rare examples, but gives them tiny weight: their share stays at {{diag:craig:0.05:minority_mass_gamma}}%, exactly as biased as the full data.
- **EPIC** (a filter that removes "odd" points as suspected bad data) deletes them: {{epicf:0.05:minority_share_of_dropped}}% of what it removes are minority examples, though they are only 5% of the data.
- **Our fix:** give each SPARE-found group its own quota. With 5% of the data, WGA is {{trainA:0.99:strat_random_equal:0.05:test_wga:mean}}% with quota + random picks, matching training on all data with SPARE ({{ref:0.99:spare:test_wga:mean}}%), and {{trainA:0.99:gcfl_equal:0.05:test_wga:mean}}% with quota + smart picks ("GC-FL"); random 5% gets {{trainA:0.99:random+spare:0.05:test_wga:mean}}%.

**Task B: our teammate's project, plus our idea.** In *federated learning*, many devices train one model together without sharing data; in the *asynchronous* version, fast devices report more often. Our teammate showed that if the rare examples live on slow devices, the server barely hears them; in our reimplementation of his setup, WGA falls from {{B:async+fedSPARE, slow=majority:test_wga:mean}}% to {{B:async+fedSPARE, slow=minority:test_wga:mean}}%. His fixes work on the server (amplify slow devices, or remember their last answer). **Our idea:** give slow devices *less work per round* so they report as often as everyone else.

![](../figures/group_update_bar.png){width=84%}

- **Less work helps most.** Running fewer training steps on slow devices (with the loss scaled up to match) keeps WGA at {{B:+fewer local steps (slow), scaled:test_wga_late:mean}}% on average over the second half of training, vs {{B:+group-weighted cache:test_wga_late:mean}}% for the best server fix (chart; no model selection). The training curves are unstable, so the best checkpoint looks better for both ({{B:+fewer local steps (slow), scaled:test_wga:mean}}% vs {{B:+group-weighted cache:test_wga:mean}}%).
- **Smart picking doesn't pay off here.** Our coreset (GC-FL) reaches {{B:+GC-FL coreset (slow):test_wga_late:mean}}%: choosing *which* examples to keep costs the slow devices time they could have spent reporting.
- **EPIC-style picking hurts again** ({{B:+EPIC subset (slow):test_wga_late:mean}}%), because it throws away the rare examples.

**Bottom line.** Standard data selection either shrinks the minority's voice (CRAIG) or deletes it (EPIC); a per-group quota fixes this. For slow devices, the most promising cure is *less work*, and the selection only has to avoid hurting the minority. Proposal: add "less work on slow devices" to the teammate's project as a fourth component, with our coreset and EPIC as honest ablations.

**Caveats.** Toy dataset, 2–3 seeds; async training oscillates between checkpoints; timing counts compute only (no communication cost); it relies on SPARE finding the groups cleanly. Next: more seeds, harder data, the communication-cost check.
