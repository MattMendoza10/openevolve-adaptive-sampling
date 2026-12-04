# Representation Evolve

**Investigating Representation-Dependent Evolvability in LLM-Driven Program Search**

Matthew Mendoza and Ivan Perez · The University of Texas at El Paso · CS 5390

AlphaEvolve combines language-model code edits, automated evaluators, and an evolutionary archive. Novikov et al. used it to discover faster matrix multiplication algorithms and improved mathematical constructions. OpenEvolve implements this style of search in an open-source system. It normally sends the selected parent’s stored source to the model. We ask whether two presentations of the same tested behavior have different **evolvability**, meaning their potential to yield improved offspring. Fitness measures the current program’s performance. [AlphaEvolve paper](https://arxiv.org/abs/2506.13131) · [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve)

## Approach

```text
Parent → source variants → behavior checks → choose form → Gemini rewrite → evaluate child
   ↑                                                                          │
   └───────────────── MAP-Elites population update (Experiments 4–5) ──────────┘
```

Hand-written AST-guided rules generate three forms. Original keeps the source as stored. Modular extracts a supported placement or sampling loop into a helper. Explicit expands nested clamps into intermediate assignments. In a saved minimization parent, the original expression `max(-5, min(5, bx + dx))` becomes `upper_limited_1 = min(5, bx + dx)` followed by `clipped_1 = max(-5, upper_limited_1)`. The modular version moves the initial grid into `sample_initial_grid()`. Empirical fixture checks establish the observed equivalence. [Saved forms and implementation](code/examples/representation_evolve/)

- **Empirical Representation Selection (ERS)** tries each form three times, then commits 21 attempts to the form with the highest observed average positive fitness gain.
- **Adaptive Empirical Representation Selection (A-ERS)** starts with nine probes and updates the choice after each attempt. Form *i* receives score `mean_positive_gain(i) + 0.02 × sqrt(ln(t) / n_i)`. Here *t* is the total previous attempts and *nᵢ* is the number using form *i*. The bonus favors forms with fewer trials.
- **Experiments 1–3 and 6** use fixed parents. **Experiments 4–5** allow admitted offspring to become parents in OpenEvolve’s MAP-Elites archive. Live adaptive selection pools outcomes across changing parents, uses only currently eligible forms, and excludes forced original-only attempts from the UCB counts.

## Results

| Experiment | Attempts | Result |
| --- | ---: | --- |
| 1 · Does representation matter? | 180 | Modular produced **50.1%** higher mean positive gain than original (0.04345 versus 0.02894, using displayed means). It led on four of six parents. [Per-parent figure](results/figures/stage1-paired-gain.pdf) |
| 2 · Can probes pick the best form? | 2,160 | ERS’s selected form gained **33.8%** less on follow-up than during probes. No parent chose the same form across all repeats. ERS showed no clear edge over modular-only. [Selection figure](results/figures/stage2-ers-decisions.pdf) |
| 3 · Can adaptation help? | 540 | A-ERS averaged **5.21%** higher held-out fitness than historical ERS (0.61729 versus 0.58674). The parent-paired 95% bootstrap interval was [0.00471, 0.05348] in fitness units. Its search lead preceded adaptation. [Paired figure](results/figures/stage3-paired-and-postprobe.pdf) |
| 4 · Does it help in live evolution? | 360 | Adaptive finished **5.56% below random** on held-out fitness. Standard, random, and adaptive averaged 0.54606, 0.53388, and 0.50420. [Paired figure](results/figures/stage4-evolution.pdf) |
| 5 · Does it transfer to circle packing? | 180 | Adaptive averaged **+13.72%** versus standard and **+10.72%** versus random. The paired intervals crossed zero. All nine runs yielded certified layouts. [Performance](results/figures/stage5-packing-performance.pdf) · [Layouts](results/figures/stage5-certified-layouts.pdf) |
| 6 · Does adaptation help after identical probes? | 918 | A-ERS averaged **7.02%** higher final held-out fitness than paired ERS (0.60322 versus 0.56367). The paired difference was +0.03955, with a 95% parent-level bootstrap interval of [0.00021, 0.07518]. |
| **Total** | **4,338** | Six completed live experiments across two benchmarks. Shared probes in Experiment 6 count once. |

### Experiment 6 · Shared probes, paired continuations

Experiment 6 addresses Experiment 3’s pre-adaptation lead. Each of the six fixed parents ran three paired repetitions. Both arms inherited the same nine fresh offspring, three per representation, and started from the same best search fitness at call 9. They chose the same representation at call 10, then received separate, interleaved Gemini generations through call 30. ERS kept its initial choice. A-ERS updated its UCB scores after each attempt with `c = 0.02`. The study used 162 shared requests and 378 continuation requests per arm.

A-ERS led on final held-out fitness for 11 of 18 pairs and five of six parents after averaging repetitions. The held-out interval barely cleared zero. The secondary post-probe search gain favored A-ERS by +0.01687, with a 95% interval of [−0.00001, +0.03746]. This supports adaptation on the tested fixed parents and leaves performance in multigenerational search open.

The downloadable archives below cover Experiments 1–5. Experiment 6’s runner and completed journal are in the research workspace at `examples/representation_evolve_paired/` and `results/representation-evolve-paired/fresh-v1/`. From the research workspace root, you can audit the saved statistics and figures without a Gemini key:

```bash
MPLBACKEND=Agg .venv/bin/python -B -m examples.representation_evolve_paired.runner analyze \
  --output results/representation-evolve-paired/fresh-v1
```

### Paper comparison · 26 circles in a unit square

We chose **Figure 14, left panel, Appendix B.12** because it gives an independently checkable objective beyond function minimization. The task maximizes the sum of the radii of 26 disjoint circles in a unit square. We evolved fresh programs from OpenEvolve’s unmodified upstream starter and withheld both reference solutions from the model. The best independently generated certificate was **2.629254** versus the paper’s **2.635** lower bound, a shortfall of **0.005746 (0.218%)**. The separate supplied-coordinate verification in [data/](data/) is historical provenance. [Published result](https://arxiv.org/html/2506.13131v1#A2.SS12)

| Paired seed | Standard | Random | Adaptive | Adaptive − standard |
| --- | ---: | ---: | ---: | ---: |
| 2601 | 2.007928 | 2.623207 | 2.293513 | +0.285585 |
| 2602 | 2.603591 | 2.191087 | 2.622811 | +0.019219 |
| 2603 | 2.023834 | 2.000903 | 2.629254 | +0.605420 |
| **Mean** | **2.211784** | **2.271732** | **2.515193** | **+0.303408** |

Adaptive won all three pairs against standard. This is an exploratory result from three paired seeds on one instance. Much of the lead over random was already present at first feasibility. Our single Gemini 3.5 Flash-Lite model, one island, and 20 attempts per run differ from AlphaEvolve’s distributed Gemini 2.0 Flash/Pro setup. The paper does not give a matching mutation count for this packing result. The comparison concerns solution quality. [AlphaEvolve methods](https://arxiv.org/html/2506.13131v1) · [Experiment 5 analysis](results/experiment-5.md)

## Repository layout

```text
code/
  openevolve/                         Vendored OpenEvolve 0.4.1 plus mutation hook
  examples/representation_evolve/    Experiments 1–4, fixtures, evaluators, tests
  examples/representation_evolve_circle_packing/   Experiment 5 and tests
  examples/circle_packing/            Unchanged upstream starter
  audit_packing.py                    Offline audit of saved packing certificates
  requirements.txt                    Tested direct dependencies
data/                                 Data provenance and earlier reference coordinates
results/                              Immutable journal bundles, checksums, and original figures
poster/                               Final poster PDF and presentation guide
report/                               Two-page report PDF with references
LICENSE                               Apache-2.0
.gitignore                            Local environments, secrets, extracted data and new runs
```

## Install and verify offline

Use **Python 3.11** (tested with **3.11.18**), Git, Bash, and tar on macOS or Linux. The original experiments ran on macOS arm64. Plan for approximately 1 GB of free disk space and a laptop CPU. Installation needs package-index access. Extract the archives once per checkout. Analysis and tests use no Gemini credentials.

```bash
git clone https://github.com/MattMendoza10/openevolve-adaptive-sampling.git
cd openevolve-adaptive-sampling
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt -e ./code
python -m pip check

mkdir -p code/results
(cd results && shasum -a 256 -c SHA256SUMS)
for bundle in results/*.tar.gz; do
  tar -xkzf "$bundle" -C code
done

cd code
export PYTHONHASHSEED=0
export MPLBACKEND=Agg
work="$(mktemp -d)"
python -B -m examples.representation_evolve_circle_packing.runner smoke \
  --output "$work/packing-smoke"
```

Expect 12 scripted mutation slots and an audit under `$work/packing-smoke/analysis/`. Their scores are simulated workflow checks. Run the commands below from **`code/`** in the same activated shell.

### Reproduce the published analysis without a key

```bash
review="$(mktemp -d)"
python -B -m examples.representation_evolve.reproduce 1 verify --output "$review/equivalence"
python -B -m examples.representation_evolve.validate_reproduction
python -B -m unittest examples.representation_evolve_circle_packing.test_experiment
for stage in 1 2 3; do
  python -B -m examples.representation_evolve.reproduce "$stage" analyze --output "$review/e$stage"
done
python -B -m examples.representation_evolve.run_evolution analyze \
  --output results/representation-evolve/stage4-frozen --analysis-output "$review/e4"
python -B audit_packing.py results/representation-evolve-circle-packing/live "$review/e5"
printf 'Reproduced analyses: %s\n' "$review"
```

Expect **2.629254** from the final audit. It verifies the journal checksums and recomputes certified geometry from saved coordinates without running offspring code. The fixed-parent validator compares regenerated statistics against the archived tables. Analysis writes new CSVs and PDF/PNG figures under `$review`. Experiments 1 and 2 also create sibling `e1-poster/` and `e2-poster/` figure directories. The [archive inventory](results/README.md) maps each output to its originating data.

## Fresh Gemini experiments

The commands below issue paid generations. Use your own key and keep it outside Git. The runners read `GEMINI_API_KEY` from the shell or accept a private mode-600 file via `--api-key-file`. [Placeholder configuration](.env.example)

```bash
printf 'Gemini API key: '
read -r -s GEMINI_API_KEY
printf '\n'
export GEMINI_API_KEY
live="$PWD/../live-runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$live"

# Run only the experiment(s) you intend to pay for.
python -B -m examples.representation_evolve.reproduce 1 run --output "$live/e1" --spend-cutoff-usd 4

python -B -m examples.representation_evolve.reproduce 2 prepare --output "$live/e2"
python -B -m examples.representation_evolve.reproduce 2 run --output "$live/e2" --spend-cutoff-usd 10

python -B -m examples.representation_evolve.reproduce 3 prepare --output "$live/e3"
python -B -m examples.representation_evolve.reproduce 3 run --output "$live/e3" --spend-cutoff-usd 3

python -B -m examples.representation_evolve.run_evolution prepare --output "$live/e4"
python -B -m examples.representation_evolve.run_evolution run --output "$live/e4" --spend-cutoff-usd 4

python -B -m examples.representation_evolve_circle_packing.runner prepare --output "$live/e5"
python -B -m examples.representation_evolve_circle_packing.runner run --output "$live/e5" --spend-cutoff-usd 2

unset GEMINI_API_KEY
```

| Experiment | Inputs and run configuration | Recorded runtime and estimated price |
| --- | --- | --- |
| 1 | Six bundled minimizer parents × three forms × ten trials | ~10 min · $0.57 |
| 2 | Experiment 1 archive for provenance. Six parents × four arms × three repetitions × 30 attempts | ~115 min · $6.94 |
| 3 | Completed Experiment 2 archive for historical controls. Six parents × three repetitions × 30 fresh A-ERS attempts | ~29 min · $1.71 |
| 4 | Starting fixture `fixed-explore-11`. Three strategies × paired seeds 1901–1903 × 40 attempts | ~11 min · $0.79 |
| 5 | Upstream circle-packing starter. Three strategies × paired seeds 2601–2603 × 20 attempts | ~30 min · $1.03 |

To resume, repeat the **run** command with the same output path and environment. Experiment 1 requires `--acknowledge-unconfirmed` if a reserved request lacks a saved response. Experiments 2–5 consume such reservations without resending. Experiment 5 seals the preparing machine’s Python, NumPy, SciPy, OS and architecture. For a fresh experiment, prepare locally. For a resumed experiment, keep the original environment.

The fixed-parent runners save source variants, manifests, requests, responses, offspring, and scoring traces under `trials/` or `attempts/`. For fresh runs of Experiments 1–3, use the matching `reproduce N analyze` command with `--input "$live/eN"` and a new `--output`. Experiment 2 defaults to the archived Experiment 1 provenance. Experiment 3 defaults to the archived Experiment 2 control. A custom control needs `--baseline` for prepare and analysis. Experiments 4–5 also save locked winners, final evaluations or certificates, and automatic `analysis/` with PDF/PNG plots. The cost estimates reflect recorded token use. Fresh generations are stochastic and costs and runtime may vary.

## Implementation and limits

The vendored OpenEvolve base is **0.4.1** at upstream commit [`4c0fa22`](https://github.com/algorithmicsuperintelligence/openevolve/commit/4c0fa22bf285edef43484b2fa470d095757e1110). The worker hook supplies the verified mutation source while retaining the original population code. Gemini uses temperature **0.7**, cap **4,096** output tokens, and full rewrites. Runs seal code and configuration hashes. [Minimization protocol](code/examples/representation_evolve/README.md) · [Circle-packing protocol](code/examples/representation_evolve_circle_packing/README.md)

- **Minimization.** The 2D solvers have a 64-query budget per landscape. Fitness is `1 / (1 + mean objective at returned points / 4)`. Positive gain is the child's increase above its parent, floored at zero. The search generator seed is 1221, with verification seeds 1201–1202 and solver seeds 61 and 197. Experiment 1 fixtures verify 36 cases per form. Experiments 2–3 score winners on 16 landscapes from seeds 1241–1242. Experiment 4 uses separate seeds 6201–6202. Experiment 1 schedules with seed 58031 and Experiment 2 with seed 261128. Experiment 3’s seeded orders and every interleaved slot are in its frozen protocol and schedule.
- **Packing.** Fitness is the certified radius sum divided by 2.635. The verifier trims each radius by 10⁻⁹, then checks positive radii, containment, and all 325 non-overlap inequalities. Across two fresh constructor processes, seed 61 must reproduce the ordered layout. Final winners are locked and independently recertified on the same instance.
- **Interpretation.** Representation affected offspring gains under the tested model. Early probes were unreliable. Experiment 3 had historical controls and a pre-adaptation search lead. Experiment 4 showed no final-fitness advantage. Experiment 5’s intervals crossed zero and it did not reach the published bound. Experiment 6 added concurrent paired controls and found a held-out advantage for A-ERS on the tested fixed parents. Broader transformation coverage, more tasks, and rewards tied to final search quality remain open research directions.

## References and acknowledgements

[Novikov et al., AlphaEvolve (2025)](https://arxiv.org/abs/2506.13131) · [Sharma, OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) · [Mouret and Clune, MAP-Elites](https://arxiv.org/abs/1504.04909) · [Auer et al., finite-time bandit analysis](https://doi.org/10.1023/A:1013689704352)

Prepared for Prof. Nan Jiang’s CS 5390 course at UTEP. Thanks to the OpenEvolve contributors. [Poster](poster/representation-evolve-poster.pdf) · [Report](report/mendoza-perez_representation-evolve_2page_report.pdf) · [License](LICENSE)
