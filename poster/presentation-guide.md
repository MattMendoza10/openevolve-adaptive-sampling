# Representation Evolve · Presentation guide

## Two-author script

About 310 spoken words, split roughly evenly. At 130–145 words per minute, allow about 2:10–2:25 for speech and another 10–15 seconds for pointing and the handoff. Rehearse with the printed poster to check your pace.

### Matthew Mendoza · Left column, then Experiments 1–2

> AlphaEvolve repeatedly asks a language model to edit programs, tests the edits, and keeps promising programs for future rounds. It found faster matrix multiplication algorithms and better circle packings. We asked whether the way a program is written changes how easy it is for a model to improve it.
>
> These examples show the same parent with a loop moved into a helper or a nested clamp split into steps. We generate those changes without extra model calls and verify that behavior matches on our tests.
>
> First, we kept parents fixed. Modular code produced fifty percent more positive fitness gain on average than original code, but it led on only four of six parents. That motivated us to test whether early samples could choose the right form. Our second experiment committed to the form that won a short probe. Its average gain fell by about a third on later calls. Ivan will show what happened when we let the policy change its mind.

### Ivan Perez · Experiment 3, then the right column

> Our adaptive policy favors forms with good results and gives under-tested forms another chance. It scored five percent higher on held-out minimization cases than historical ERS, but its search lead appeared before adaptation started.
>
> Next we let generated programs become parents. The mechanism worked inside OpenEvolve, but adaptive selection finished below random selection on held-out fitness. A mutation that improves one parent can still lead to a weaker final solver.
>
> We then tried AlphaEvolve’s published twenty-six-circle benchmark because we could certify the layouts and compare radius sums directly. All nine runs found a valid packing. Our best reached 2.629254, about two tenths of a percent below the published 2.635. We used a single model and twenty calls per run. With three paired seeds, adaptive had the strongest observed results, but the intervals crossed zero. Source form matters. Picking a form that reliably helps across tasks remains open.

## Pointing cues and transitions

| From → to | Cue |
|---|---|
| Motivation → method | Point to Figure 1. “We changed the source presentation and checked that the tested behavior matched.” |
| Figure 2 → Exp. 1 | Trace the orange steps. “We first held the parents fixed to measure the effect of source form on one mutation.” |
| Exp. 1 → Exp. 2 | Point to the parent dots. “The average favored modular, yet different parents favored different forms. Could early calls tell us which one to use?” |
| Exp. 2 → Exp. 3 | Point to the letter grid, then hand off. “Early winners were unstable. What if we could change the choice?” |
| Exp. 3 → Exp. 4 | Follow the feedback arrow with your finger. “Now let an offspring become a future parent.” |
| Exp. 4 → Exp. 5 | Move to the layouts. “Would the same workflow work on a different objective with a published quality target?” |

## Terms to explain in one sentence

| Term | Plain-language explanation |
|---|---|
| AlphaEvolve | DeepMind’s system uses language models to propose code changes, automated tests to score them, and an archive to choose ideas to build on. |
| OpenEvolve | The open-source evolutionary coding system we used for the live integration experiments. We added a choice of source form before mutation. |
| MAP-Elites | An archive that preserves strong programs across different regions of a feature map. Programs can be useful as parents even when they are not the overall best. |
| Evolvability | A program’s potential to produce improved offspring when mutated. We measured the model’s response to different presentations of the same tested behavior. |
| ERS | Empirical Representation Selection tries three mutations per form, then uses the form with the best observed mean positive gain for the remaining 21 attempts. |
| A-ERS | Adaptive Empirical Representation Selection starts with those nine probes, then updates an upper confidence bound after each attempt. Its score combines observed gain with a bonus for less-tested forms. |

## Likely questions

**How did you know the forms behaved equivalently?**

For Experiment 1, each of 18 forms passed 36 checks, including ordered objective queries, returned points and objective-call counts. In the integration experiments, a transformed form became eligible only after passing its benchmark checks. Circle-packing checks compared the ordered layouts in fresh processes. These are empirical checks over specific fixtures.

**What does the 50.1% measure? Why use positive gain?**

It is the relative increase from the original mean of 0.02894 to the modular mean of 0.04345, using the displayed means. For a successful improvement, gain is the child’s fitness minus its parent’s fitness. Attempts without a positive gain contribute zero. This measures the size of useful improvements per attempt and is separate from signed average quality or the rate of improvements.

**Did ERS fail because three probes per form were too few?**

The selected form’s later mean gain fell 33.8%, and every parent’s selection varied across repetitions. Sparse probes and choosing the maximum of noisy averages are plausible explanations. We did not vary probe count, so we cannot isolate either mechanism.

**Does the Experiment 3 confidence interval prove that adaptation helped?**

It quantifies uncertainty in the paired comparison against historical ERS. A-ERS already led in search fitness before the allocation policies diverged. Concurrent interleaved controls would better isolate adaptation. The comparison supports an observed held-out advantage.

**Why might the adaptive policy lose in live evolution?**

The selection reward measures improvement relative to the current parent. Improving a weak parent may leave the best final solver unchanged. The sets of eligible forms also changed as the populations evolved. These are explanations to test, alongside ordinary run-to-run variation.

**Why pick circle packing, and what did you reproduce?**

Figure 14’s left panel gives a published numerical target on a distinct benchmark. We started from the upstream OpenEvolve solver and evolved fresh programs without supplying the published solution or the archived best solver. We certified the geometry and reached 2.629254 versus 2.635. That is a reproduction attempt on the same objective, with a shortfall of 0.218%.

**Was the computation comparable to AlphaEvolve?**

Our nine runs had 20 mutation calls each, a single Gemini 3.5 Flash-Lite model, and one OpenEvolve island per run. The original paper describes a distributed system and a Gemini 2.0 Flash/Pro ensemble. Appendix B.12 does not report a matching per-run packing call budget. Those differences may contribute to the shortfall, but the experiment does not separate their effects. [AlphaEvolve paper, Sections 2.3 and 2.6 and Appendix B.12](https://arxiv.org/html/2506.13131v1#A2.SS12)

**Did adaptation produce the best packing?**

The adaptive arm produced the best certified layout and led in mean final radius sum. It beat random on two of three paired seeds, and the paired intervals crossed zero. Most of the mean lead over random was already present at first feasibility. The result shows the framework transferred to this benchmark and motivates a larger comparison.

**How did you certify a packing?**

The evaluator independently summed the 26 radii and checked that all circles had positive radii, stayed in the unit square, and passed all 325 non-overlap checks after the fixed numerical trim. Each locked winner was recertified in fresh processes on the same instance.

**What would you try next?**

Test broader transformation coverage and concurrent paired controls on more benchmarks. Then compare the parent-relative reward with rewards based on improving the run’s best solver or a lineage’s later performance.
