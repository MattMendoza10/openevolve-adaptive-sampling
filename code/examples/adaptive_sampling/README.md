# Run the adaptive sampling study with Gemini

Complete the [project setup](../../../README.md#quick-start) first. Run the setup below from the repository root in a macOS or Linux terminal. Paste your Google AI Studio key when prompted. This sets the key for the current terminal session.

```sh
source .venv/bin/activate
printf 'Paste your Gemini API key and press Enter: '
read -r -s OPENAI_API_KEY
printf '\n'
export OPENAI_API_KEY
export OPENAI_API_BASE=https://generativelanguage.googleapis.com/v1beta/openai/
export OPENAI_MODEL=gemini-3.5-flash-lite
export PYTHONHASHSEED=0

run_root="$PWD/live-runs"
mkdir -p "$run_root"
cd code
```

Run the remaining commands in that same terminal, from `code/`.

## Check one candidate

```sh
check=$(mktemp -d "$run_root/check.XXXXXX")
python -m examples.adaptive_sampling.benchmark run \
  --split dev --output "$check" --tasks coverage --methods stock \
  --budget 1 --attempt-cap 1 --seeds 11
```

If the check reports `complete, 1 evaluations`, confirm that `failed_evaluations` is 0 in `"$check/dev/summary.json"`. The benchmark counts candidate evaluations even when a candidate fails. Once a valid candidate has been scored, choose one of the runs below.

## Small live pilot

The pilot compares stock, the stagnation rule, and DQN on one coverage seed with 10 candidate evaluations per run. Training is local. The two `run` commands call Gemini. Each command starts after the previous step succeeds.

```sh
study=$(mktemp -d "$run_root/pilot.XXXXXX")
printf 'Pilot results directory: %s\n' "$study"

python -m examples.adaptive_sampling.benchmark train \
  --models "$study/models" --budget 10 && \
python -m examples.adaptive_sampling.benchmark run \
  --split dev --output "$study" --tasks coverage \
  --budget 10 --attempt-cap 15 --seeds 11 && \
python -m examples.adaptive_sampling.benchmark calibrate \
  --output "$study" --models "$study/models" && \
python -m examples.adaptive_sampling.benchmark run \
  --split test --output "$study" --models "$study/models" \
  --tasks coverage --methods stock stagnation dqn \
  --budget 10 --attempt-cap 15 --seeds 21
```

## Full report study

This uses a fresh results directory, 100 candidate evaluations per run, two development seeds per task, and three matched held-out coverage seeds per policy.

```sh
study=$(mktemp -d "$run_root/study-100.XXXXXX")
printf 'Study results directory: %s\n' "$study"

python -m examples.adaptive_sampling.benchmark train \
  --models "$study/models" --budget 100 && \
python -m examples.adaptive_sampling.benchmark run \
  --split dev --output "$study" --tasks coverage minimize \
  --budget 100 --attempt-cap 300 --seeds 11 12 && \
python -m examples.adaptive_sampling.benchmark calibrate \
  --output "$study" --models "$study/models" && \
python -m examples.adaptive_sampling.benchmark run \
  --split test --output "$study" --models "$study/models" \
  --tasks coverage --methods stock stagnation dqn \
  --budget 100 --attempt-cap 300 --seeds 21 22 23
```

All policies use the same prompts, one island, and one worker. Each coverage instance allows 64 objective queries, and the score is the mean fraction of the exact optimum achieved. Calibration uses separate development runs to set the target before held-out testing. The DQN trains on 500 simulated episodes and uses frozen weights for live search.

## Read results and recover failed runs

- Open `"$study/test/summary.json"` for target hits, evaluations to target, and mean final scores. See `"$study/test/curves.csv"` for the score after each evaluation.
- If calibration reports that the development target must exceed the seed score, inspect the development results and pass `--target coverage=VALUE` to the calibration command. Choose the target before testing. For the full study, apply the same process to `minimize` if needed.
- If Gemini returns repeated `429` or `503` errors, wait for requests to succeed before retrying. Reuse the same study directory and settings, and add `--retry-errors`. This keeps completed runs and retries runs saved as `error` or `interrupted`. Archive runs marked `attempt_cap` before rerunning them.
- To regenerate poster figures from a finished study, install Matplotlib if needed and run the plotting command from `code/`:

```sh
python -m pip install matplotlib
python plot_results.py --study "$study" --output "$study/figures" \
  --tasks coverage --methods stock stagnation dqn --details
```
