# Comparing Adaptive Search Policies in OpenEvolve

Matthew Mendoza and Ivan Perez · CS 5390 AI Scientific Discovery · UT El Paso

We verified a published circle packing and tested two ways to change how OpenEvolve picks parent programs. In *AlphaEvolve: A coding agent for scientific and algorithmic discovery*, Novikov et al. combine LLM-generated code edits, evaluator feedback, and an evolutionary archive to improve algorithms and find mathematical constructions. Our reproduction checks the 26-circle construction in Figure 14. Our separate experiment compares stock OpenEvolve, a stagnation rule, and a deep Q-network (DQN). [AlphaEvolve paper](https://arxiv.org/abs/2506.13131)

## Quick start

On macOS or Linux, open a terminal with Git and Python 3.10 or newer. Clone the repo, create a virtual environment, and install the bundled OpenEvolve package.

```sh
git clone https://github.com/MattMendoza10/openevolve-adaptive-sampling.git
cd openevolve-adaptive-sampling
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e ./code
```

Run the offline smoke test from the repository root. It uses scripted LLM responses and deliberately exercises generation and evaluation failures. Expect 12 completed runs and a summary at `live-runs/smoke/smoke/summary.json`. It needs no API key.

```sh
(cd code && python -m examples.adaptive_sampling.benchmark smoke --output ../live-runs/smoke)
```

### Reproduce the report without Gemini

```sh
python code/verify_packing.py
python -m pip install matplotlib
python code/plot_results.py --study results --output live-runs/reproduced-figures \
  --tasks coverage --methods stock stagnation dqn --details
```

The verifier prints the published radii sum, **2.635862756414**, and the adjusted OpenEvolve sum, **2.635977368841**. The plotting command writes a PDF and PNG for each figure in `live-runs/reproduced-figures/`. The [saved results](results/) and [original figures](results/figures/) are included in the repo.

To rerun the saved OpenEvolve constructors, run `python -m pip install scipy`, then `python code/verify_packing.py --rerun-openevolve`.

### Run with Gemini

Follow the [live-run guide](code/examples/adaptive_sampling/README.md) to set your API key, try one candidate, and run either a small pilot or the full study. The full study used 1,200 development and 900 held-out candidate evaluations and took about an hour on a laptop with Gemini API access.

## Results

The published circles passed the geometry checks and summed to **2.6358627564**, confirming the reported bound of 2.635. A saved OpenEvolve community construction passed our exact decimal check after a 10⁻⁹ reduction per radius and summed to **2.6359773688**. The construction is credited to its upstream author in the data notes. [Data and provenance](data/README.md)

| Held-out coverage policy | Hits | Mean evaluations to target | Mean final score |
| --- | ---: | ---: | ---: |
| Stock OpenEvolve | 3/3 | 5.33 | **0.9805** |
| Stagnation rule | 3/3 | **1.33** | 0.9792 |
| DQN | 3/3 | 4.33 | 0.9751 |

All target hits preceded the first sampling switch, leaving its effect on efficiency open. The DQN did change mixes on every seed. On seed 23, two zero-reward programs became ancestors of a later new best.

## Methods

The controller changes how OpenEvolve samples a parent. Gemini 3.5 Flash-Lite generates edits, and the OpenEvolve archive retains programs. We used one island and one worker. Development compared fixed mixes on generated coverage and minimization tasks. Held-out coverage used separate instances, a 64-query limit per instance, and three matched seeds per policy. The benchmark records target hits, evaluations to target, and final best scores. The DQN learns in simulation and uses frozen weights in live tests.

## Repository layout

- [code/](code/) contains OpenEvolve at upstream revision `4c0fa22` with our parent-sampling changes, the benchmark, the packing verifier, and the plotting script.
- [data/](data/) contains the two circle layouts and documents the generated optimization instances.
- [results/](results/) contains development and held-out score curves, run summaries, sampling traces, and figures.
- [poster/](poster/) and [report/](report/) contain the course PDFs.

## References and acknowledgements

[DeepMind results notebook](https://github.com/google-deepmind/alphaevolve_results/blob/master/mathematical_results.ipynb) · [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) · [Community circle-packing result](https://github.com/algorithmicsuperintelligence/openevolve/issues/156)

Prepared for Prof. Nan Jiang’s CS 5390 course. Thanks to the OpenEvolve contributors and the group members who ran the experiments.
