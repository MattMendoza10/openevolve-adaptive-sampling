# Comparing Adaptive Search Policies in OpenEvolve

Matthew Mendoza and Ivan Perez · CS 5390 AI Scientific Discovery · UT El Paso

We verified a published circle packing and tested two ways to change how OpenEvolve picks parent programs. In *AlphaEvolve: A coding agent for scientific and algorithmic discovery*, Novikov et al. combine LLM-generated code edits, evaluator feedback, and an evolutionary archive to improve algorithms and find mathematical constructions. Our reproduction checks the 26-circle construction in Figure 14. Our separate experiment compares stock OpenEvolve, a stagnation rule, and a deep Q-network (DQN). [AlphaEvolve paper](https://arxiv.org/abs/2506.13131)

## Results

The published circles passed the geometry checks and summed to **2.6358627564**, confirming the reported bound of 2.635. A saved OpenEvolve community construction passed our exact decimal check after a 10⁻⁹ reduction per radius and summed to **2.6359773688**. The construction is credited to its upstream author in the data notes. [Data and provenance](data/README.md)

| Held-out coverage policy | Hits | Mean evaluations to target | Mean final score |
| --- | ---: | ---: | ---: |
| Stock OpenEvolve | 3/3 | 5.33 | **0.9805** |
| Stagnation rule | 3/3 | **1.33** | 0.9792 |
| DQN | 3/3 | 4.33 | 0.9751 |

All target hits preceded the first sampling switch, leaving its effect on efficiency open. The DQN did change mixes on every seed. On seed 23, two zero-reward programs became ancestors of a later new best.

## Repository layout

- [code/](code/) contains OpenEvolve at upstream revision `4c0fa22` with our parent-sampling changes, the benchmark, the packing verifier, and the plotting script.
- [data/](data/) contains the two circle layouts and documents the generated optimization instances.
- [results/](results/) contains development and held-out score curves, run summaries, sampling traces, and figures.
- [poster/](poster/) and [report/](report/) contain the course PDFs.

## Reproduce the results

Run from the repository root with Python 3.10 or newer.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e ./code matplotlib
python code/verify_packing.py
python code/plot_results.py --study results --output results/figures \
  --tasks coverage --methods stock stagnation dqn --details
```

The geometry check and plots run locally without an API key. To rerun the saved OpenEvolve constructors, install SciPy and use `python code/verify_packing.py --rerun-openevolve`. To check the live-run pipeline without API calls, run `(cd code && python -m examples.adaptive_sampling.benchmark smoke --output /tmp/adaptive-sampling-smoke)`.

For the [live study commands](code/examples/adaptive_sampling/README.md), use a Gemini API key for Flash-Lite. All policies use the same prompts, a single island, and one worker. In development, fixed mixes run on generated coverage and minimization instances. Held-out coverage uses separate instances and three matched seeds per policy. The score measures the fraction of the exact optimum achieved under a 64-query limit per instance. The DQN trains in simulation and uses frozen weights during live search. The live study used 1,200 development and 900 held-out candidate evaluations and took about an hour on a laptop plus Gemini API access.

## References and acknowledgements

[DeepMind results notebook](https://github.com/google-deepmind/alphaevolve_results/blob/master/mathematical_results.ipynb) · [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) · [Community circle-packing result](https://github.com/algorithmicsuperintelligence/openevolve/issues/156)

Prepared for Prof. Nan Jiang’s CS 5390 course. Thanks to the OpenEvolve contributors and the group members who ran the experiments.
