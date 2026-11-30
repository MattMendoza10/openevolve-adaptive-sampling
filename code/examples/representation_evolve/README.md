# Experiments 1–4

The [repository README](../../../README.md) contains the install, verification, offline analysis, and fresh-run commands. The [archive inventory](../../../results/README.md) explains where the data are unpacked.

- `evaluate.py` and `variants.py` define fixtures, transformations, traces, and the minimization score.
- `reproduce.py` is the portable entry point for Experiments 1–3.
- `run_evolution.py`, `evolution_variants.py`, and `evolution_evaluator.py` implement the live minimization experiment.
- `validate_reproduction.py` runs the offline tests, four scripted smokes, and archived statistic comparisons.
- `validation/` records the historical pre-live validation and full-budget simulation. The public result summary uses the completed live archives.
