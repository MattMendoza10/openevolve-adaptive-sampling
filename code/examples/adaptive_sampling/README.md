# Rerun the live adaptive sampling study

From the course repository root, activate the virtual environment described in the [main README](../../../README.md). Set `OPENAI_API_KEY` in your environment and run the following commands. Use the same model across all runs.

```sh
export OPENAI_API_BASE=https://generativelanguage.googleapis.com/v1beta/openai/
export OPENAI_MODEL=gemini-3.5-flash-lite
export PYTHONHASHSEED=0
study="$PWD/live-runs/study-100"
cd code

python -m examples.adaptive_sampling.benchmark train \
  --models "$study/models" --budget 100
python -m examples.adaptive_sampling.benchmark run \
  --split dev --output "$study" --tasks coverage minimize \
  --budget 100 --attempt-cap 300 --seeds 11 12
python -m examples.adaptive_sampling.benchmark calibrate \
  --output "$study" --models "$study/models"
python -m examples.adaptive_sampling.benchmark run \
  --split test --output "$study" --models "$study/models" \
  --tasks coverage --methods stock stagnation dqn \
  --budget 100 --attempt-cap 300 --seeds 21 22 23
```

Training uses 500 simulated episodes per learned policy. Wait for development to finish before calibrating. The test phase runs one candidate at a time. The instructions allocate 2,100 candidate evaluations plus starter evaluations, with a separate cap on generation attempts. API availability and provider randomness can change timing and outcomes. Live outputs go to `live-runs/`, which the repository ignores.
