# Experiment 5 — Representation Evolve on AlphaEvolve’s 26-circle problem

This exploratory experiment uses the same geometric objective as Figure 14, left panel of Novikov et al. It compares the untransformed source, uniform choice among verified forms, and pooled UCB choice among verified forms. All arms use the same unmodified upstream OpenEvolve starter and the same settings. The original AlphaEvolve ensemble and distributed run are outside this experiment. [Paper](https://arxiv.org/html/2506.13131v1#A2.SS12)

## Frozen protocol

- Standard, random, and adaptive arms. One active OpenEvolve MAP-Elites island per run, 20 slots each at paired seeds 2601, 2602, and 2603, 180 total slots.
- Gemini 3.5 Flash-Lite, temperature 0.7, 4,096 output tokens, full rewrites, no transport retries. The upstream starter is source-hash verified. Published and archived best layouts do not initialize the population and are not passed to the model.
- Pooled run-level UCB uses the Experiment 4 policy with coefficient 0.02. Its reward is positive improvement in geometry-certified fitness relative to the sampled parent. A forced original-only slot consumes the ordinary mutation budget and is excluded from the adaptive counts.
- Original returns the stored source. Modular extracts one supported top-level placement loop into a helper. Explicit splits a supported NumPy clip into lower and upper operations. The conservative rules may decline to transform evolved code. A transformed form is eligible only after its ordered coordinates and radii match those of the original across fresh processes. The unmodified upstream starter has one narrowly scoped exception to the certificate requirement, described below.
- Each execution has a 15-second process timeout, one-thread numerical-library settings, a reduced environment without service credentials, and numeric JSON output. Each eligible candidate must produce an identical ordered output in two fresh processes seeded at 61. This probes determinism on one instance. The evaluator recomputes all scores and rejects malformed or infeasible outputs.
- The certified sum subtracts **0.000000001 from every radius** using decimal arithmetic, then checks positive radii, all unit-square constraints, and all 325 squared pairwise inequalities. The paper comparison uses raw units of radius sum and the 2.635 bound. OpenEvolve fitness is the certified sum divided by 2.635. Final winners are locked before fresh-process recertification, with the ordered output compared against the saved winning trace.
- Each request slot is reserved before dispatch. Acknowledged responses are saved before evaluation. An unconfirmed slot is consumed and never resent. Resume replays parent draws and archive admissions without further calls for those slots. The estimated cutoff is **$2 maximum** including conservative reserves. Lower cutoffs are permitted.

The evaluator’s credential-free environment and bounded subprocess are execution controls. It does not supply a general-purpose filesystem or network sandbox for untrusted code.

### The upstream starter is uncertified

The original deterministic starter gives two circles radius zero at the same point and has a permissive radius sum of approximately 0.959764217. The upstream validator permits nonnegative radii. All three verified source forms return exactly that same degenerate output. This protocol requires strictly positive radii, so the **unchanged** upstream program seeds every population at fitness zero, is only a source for mutation, and cannot appear as a certified result. The variant names describe source forms of that same program. They are not evidence of feasible starter geometry.

A run that never finds a feasible output has no certified radius sum or paper gap. It contributes zero to all-run, fixed-budget strategy and paired summaries, while the certified-only mean and run count are reported separately. The output tables give the descriptive difference versus the published upstream starter’s permissive raw sum for successful runs. They do not present that number as an improvement between two certified geometries.

## Prepare, validate, and run

Follow the [root README setup](../../../REPRODUCING.md#install-and-verify-offline), then run these commands from `code/` in the activated environment. Prepare on the machine that will run any fresh live study. NumPy, SciPy, Matplotlib, and OpenEvolve must be installed. The run seals the Python, NumPy, and SciPy versions, platform and architecture, source, configuration and schedule hashes.

```bash
export PYTHONHASHSEED=0
export MPLBACKEND=Agg

python -B -m unittest examples.representation_evolve_circle_packing.test_experiment
python -B -m examples.representation_evolve_circle_packing.runner smoke \
  --output "$(mktemp -d)/packing-offline"

run="$PWD/../live-runs/packing-$(date +%Y%m%d-%H%M%S)"
python -B -m examples.representation_evolve_circle_packing.runner prepare --output "$run"
```

Only after live authorization, configure `GEMINI_API_KEY` or pass `--api-key-file` pointing to a private file with mode 600.

```bash
PYTHONHASHSEED=0 MPLBACKEND=Agg python -B -u \
  -m examples.representation_evolve_circle_packing.runner run \
  --output "$run" \
  --spend-cutoff-usd 2
```

Repeat the exact run command to resume. Check status after the runner exits or follow its console output while it runs. Use the root README’s `audit_packing.py` command to review the published run on a different machine.

```bash
python -B -m examples.representation_evolve_circle_packing.runner status --output "$run"
python -B -m examples.representation_evolve_circle_packing.runner analyze \
  --output "$run" --analysis-output "$(mktemp -d)/packing-review"
```

After completion, the analysis directory contains the audit, per-run, attempt, strategy and paired results, representation totals and eligibility by generation, plus vector PDF and 300-dpi PNG figures for performance trajectories and best certified layouts. Each certificate includes the original returned numbers and the certified radii. Comparison uncertainty is described through individual paired seeds and aggregates. Three seeds and one geometric instance support an exploratory result.

## Planning estimates

At Experiment 4’s observed per-call spend, 180 fresh requests project to about $0.39. Budget roughly **$0.50–$1.25** with a $2 estimated cutoff. Expect **20–60 minutes** if most generated constructors finish quickly. Repeated evaluation and verification of slow descendants can push runtime well beyond that range. No runtime estimate implies that the bound will be reached.
