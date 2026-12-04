# Experiment 5 · Live circle packing

The nine runs completed 180 attempts with 157 valid offspring, 18 invalid offspring, five timeouts and no provider errors. Each run produced a locked and independently recertified winner. The logged run used 1,188,475 reported tokens and cost an estimated $1.0324 over 30 minutes. The best layout, produced by the adaptive arm at seed 2603, certified at 2.62925428585876799. [Original winner layouts](figures/stage5-certified-layouts.pdf)

Seven runs reached feasibility on the first attempt and eight improved after the first certificate. Against random, adaptive’s mean advantage was +0.219954 at first certification and grew by another +0.023507 after feasibility. This descriptive decomposition compares certifications that can happen at different calls. The mean final paired contrasts were +0.243460 versus random and +0.303408 versus standard. Both exploratory paired 95% t intervals include zero. [First and final values](packing-feasibility-by-run.csv) · [Paired contrasts](packing-paired-sensitivity.csv)

The layouts optimize the same objective as AlphaEvolve’s Figure 14, left panel. This fresh search from the upstream starter reached within 0.218% of the published 2.635 lower bound. The experiment uses one geometric instance and three seed pairs. [AlphaEvolve paper](https://arxiv.org/html/2506.13131v1#A2.SS12)

## Final certified radius sums by seed

| Paired seed | Standard | Random | Adaptive | Adaptive − standard |
| --- | ---: | ---: | ---: | ---: |
| 2601 | 2.007928 | 2.623207 | 2.293513 | +0.285585 |
| 2602 | 2.603591 | 2.191087 | 2.622811 | +0.019219 |
| 2603 | 2.023834 | 2.000903 | 2.629254 | +0.605420 |
| **Mean** | **2.211784** | **2.271732** | **2.515193** | **+0.303408** |

Adaptive won all three pairs against standard. This is an exploratory result from three paired seeds on one instance. Much of the lead over random was already present at first feasibility. Our single Gemini 3.5 Flash-Lite model, one island, and 20 attempts per run differ from AlphaEvolve’s distributed Gemini 2.0 Flash/Pro setup. The paper does not give a matching mutation count for this packing result. The comparison concerns solution quality. [AlphaEvolve methods](https://arxiv.org/html/2506.13131v1) · [Experiment 5 performance figure](figures/stage5-packing-performance.pdf)
