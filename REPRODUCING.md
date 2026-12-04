# Reproduce Rewrite to Evolve

[Project summary](README.md) · [Archive inventory](results/README.md)

## Install and verify offline

Use **Python 3.11** (tested with **3.11.18**), Git, Bash, tar, and shasum on macOS or Linux. The original experiments ran on macOS arm64. Plan for approximately 1 GB of free disk space and a laptop CPU. Installation needs package-index access. Extract the archives once per checkout. If checksum verification or extraction fails, resolve that before running the examples. Analysis and tests use no Gemini credentials.

```bash
git clone https://github.com/MattMendoza10/openevolve-adaptive-sampling.git
cd openevolve-adaptive-sampling
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt -e ./code
python -m pip check

mkdir -p code/results
(cd results && shasum -a 256 -c SHA256SUMS) && (
  for bundle in results/*.tar.gz; do
    tar -xkzf "$bundle" -C code || exit 1
  done
)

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
python -B -m unittest examples.representation_evolve_paired.test_paired
python -B -m examples.representation_evolve_paired.runner analyze \
  --output results/representation-evolve-paired/fresh-v1
printf 'Reproduced analyses: %s\n' "$review"
```

Expect **2.629254** from the packing audit and **+0.039550** from the Experiment 6 summary. It verifies the journal checksums and recomputes certified geometry from saved coordinates without running offspring code. The fixed-parent validator compares regenerated statistics against the archived tables. Experiments 1–5 write new CSVs and PDF/PNG figures under `$review`. Experiment 6 writes them to `code/results/representation-evolve-paired/fresh-v1/analysis/` in the extracted copy. The original archives stay intact. Experiments 1 and 2 also create sibling `e1-poster/` and `e2-poster/` figure directories. The [archive inventory](results/README.md) maps each output to its originating data.

## Fresh Gemini experiments

The commands below issue paid generations. Use your own key and keep it outside Git. The runners read `GEMINI_API_KEY` from the shell or accept a private mode-600 file via `--api-key-file`. [Placeholder configuration](.env.example)

```bash
printf 'Gemini API key: '
read -r -s GEMINI_API_KEY
printf '\n'
export GEMINI_API_KEY
live="$PWD/../live-runs/$(date +%Y%m%d-%H%M%S)"
mkdir -p "$live"

```

Choose one experiment below. Each block starts a fresh paid run in its own directory.

**Experiment 1**

```bash
python -B -m examples.representation_evolve.reproduce 1 run --output "$live/e1" --spend-cutoff-usd 4
```

**Experiment 2**

```bash
python -B -m examples.representation_evolve.reproduce 2 prepare --output "$live/e2" &&
python -B -m examples.representation_evolve.reproduce 2 run --output "$live/e2" --spend-cutoff-usd 10
```

**Experiment 3**

```bash
python -B -m examples.representation_evolve.reproduce 3 prepare --output "$live/e3" &&
python -B -m examples.representation_evolve.reproduce 3 run --output "$live/e3" --spend-cutoff-usd 3
```

**Experiment 4**

```bash
python -B -m examples.representation_evolve.run_evolution prepare --output "$live/e4" &&
python -B -m examples.representation_evolve.run_evolution run --output "$live/e4" --spend-cutoff-usd 4
```

**Experiment 5**

```bash
python -B -m examples.representation_evolve_circle_packing.runner prepare --output "$live/e5" &&
python -B -m examples.representation_evolve_circle_packing.runner run --output "$live/e5" --spend-cutoff-usd 2
```

**Experiment 6**

```bash
python -B -m examples.representation_evolve_paired.runner prepare --output "$live/e6" &&
python -B -m examples.representation_evolve_paired.runner run --output "$live/e6"
```

| Experiment | Inputs and run configuration | Recorded runtime and estimated price |
| --- | --- | --- |
| 1 | Six bundled minimizer parents × three forms × ten trials | ~10 min · $0.57 |
| 2 | Experiment 1 archive for provenance. Six parents × four arms × three repetitions × 30 attempts | ~115 min · $6.94 |
| 3 | Completed Experiment 2 archive for historical controls. Six parents × three repetitions × 30 fresh A-ERS attempts | ~29 min · $1.71 |
| 4 | Starting fixture `fixed-explore-11`. Three strategies × paired seeds 1901–1903 × 40 attempts | ~11 min · $0.79 |
| 5 | Upstream circle-packing starter. Three strategies × paired seeds 2601–2603 × 20 attempts | ~30 min · $1.03 |
| 6 | Experiment 2 archive for verified source variants. 18 pairs × (9 shared + 21 ERS + 21 A-ERS attempts) | ~49 min · $2.94 ($5 estimated cutoff) |

To resume, repeat the **run** command with the same output path and environment. Experiment 1 requires `--acknowledge-unconfirmed` if a reserved request lacks a saved response. Experiments 2–6 consume such reservations without resending. Experiment 5 seals the preparing machine’s Python, NumPy, SciPy, OS and architecture. For a fresh experiment, prepare locally. For a resumed experiment, keep the original environment.

The fixed-parent runners save source variants, manifests, requests, responses, offspring, and scoring traces under `trials/` or `attempts/`. For fresh runs of Experiments 1–3, use the matching `reproduce N analyze` command with `--input "$live/eN"` and a new `--output`. Experiment 2 defaults to the archived Experiment 1 provenance. Experiment 3 defaults to the archived Experiment 2 control. A custom control needs `--baseline` for prepare and analysis. Experiments 4–6 also save locked winners, final evaluations or certificates, and automatic `analysis/` with PDF/PNG plots. The cost estimates reflect recorded token use. Fresh generations are stochastic and costs and runtime may vary.

## Implementation and limits

The vendored OpenEvolve base is **0.4.1** at upstream commit [`4c0fa22`](https://github.com/algorithmicsuperintelligence/openevolve/commit/4c0fa22bf285edef43484b2fa470d095757e1110). The worker hook supplies the verified mutation source while retaining the original population code. Gemini uses temperature **0.7**, cap **4,096** output tokens, and full rewrites. Runs seal code and configuration hashes. [Minimization protocol](code/examples/representation_evolve/README.md) · [Circle-packing protocol](code/examples/representation_evolve_circle_packing/README.md)

- **Minimization.** The 2D solvers have a 64-query budget per landscape. Fitness is `1 / (1 + mean objective at returned points / 4)`. Positive gain is the child's increase above its parent, floored at zero. The search generator seed is 1221, with verification seeds 1201–1202 and solver seeds 61 and 197. Experiment 1 fixtures verify 36 cases per form. Experiments 2–3 score winners on 16 landscapes from seeds 1241–1242. Experiment 4 uses separate seeds 6201–6202. Experiment 1 schedules with seed 58031 and Experiment 2 with seed 261128. Experiment 3’s seeded orders and every interleaved slot are in its frozen protocol and schedule.
- **Packing.** Fitness is the certified radius sum divided by 2.635. The verifier trims each radius by 10⁻⁹, then checks positive radii, containment, and all 325 non-overlap inequalities. Across two fresh constructor processes, seed 61 must reproduce the ordered layout. Final winners are locked and independently recertified on the same instance.
- **Interpretation.** Representation affected offspring gains under the tested model. Early probes were unreliable. Experiment 3 had historical controls and a pre-adaptation search lead. Experiment 4 showed no final-fitness advantage. Experiment 5’s intervals crossed zero and it did not reach the published bound. Experiment 6 added concurrent paired controls and found a held-out advantage for A-ERS on the tested fixed parents. Broader transformation coverage, more tasks, and rewards tied to final search quality remain open research directions.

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
