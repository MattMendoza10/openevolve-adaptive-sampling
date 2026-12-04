# Experiment 6 · Shared probes, paired fixed-parent continuations

## Question and frozen design

Does updating representation choices with UCB improve final quality relative to committing after the same probes?

- **Inputs.** The same six minimization parents and 18 source variants as Experiments 1–3. Copied source and equivalence fixtures are checked and sealed. Each form has 36 behavioral checks. The 2D minimization evaluator retains its 64-query limit, search seed 1221, and solver seed 61. Transformations add no calls.
- **Blocking.** Six parents × three independent repetitions. Each matched pair shares nine fresh requests, exactly three per form in a seeded order. Each response is scored once. Both arms inherit the exact offspring, scores, gains, counts and best search candidate. The runner writes and compares the two call-9 snapshots, including hashes of the nine records.
- **Continuation.** ERS commits to the form with the highest initial mean positive gain. A-ERS makes the same call-10 choice, since all forms have the same UCB bonus at that point, then updates the existing UCB rule with coefficient 0.02 after every continuation. Both use the same seeded tie order. The runner interleaves the arms as adjacent requests with randomized order at each call for a pair. Both continue to mutate representations of their fixed parent. Call 10 matches the representation and prompt across arms, and each arm receives a fresh response.
- **Budget and model.** 162 shared calls plus 378 continuation calls per arm equals 918 planned requests. Each arm sees 30 scored attempts per parent and repetition. Use Gemini 3.5 Flash-Lite, temperature 0.7, at most 4,096 output tokens, and the existing minimization prompt. The SDK has zero automatic retries. Bad offspring and provider failures count as zero positive gain. An unconfirmed reservation is consumed. Rate and service errors use the existing cooldown policy. Authentication or exhausted quota stops the run with progress saved.
- **Winners and holdout.** Highest valid search score wins, with the earliest attempt breaking ties. Shared probes are eligible. The runner locks all 36 winners before evaluating on the same fresh 16 held-out landscapes from seeds 860601 and 860602. A missing or held-out-invalid winner receives zero, as in the earlier studies. Held-out landscapes never inform allocation. Identical winner source reuses the same held-out assessment.
- **Outcomes.** The primary difference is A-ERS minus ERS final held-out fitness. The secondary difference compares improvement in the best search score from attempt 9 through 30. Compute differences inside each parent–repetition pair, average repetitions within parent, and compute a percentile 95% parent bootstrap interval by enumerating the six-parent resampling distribution. Report individual pairs and parents, follow-up choices, switches, invalid offspring, provider errors, tokens, elapsed time, and estimated cost. Six parents give limited precision. This design estimates the effect of the selection policy on these fixed parents and this model.

## Historical vs. fresh probes

The Experiment 2 archive contains all 162 ERS probe requests with 162 distinct response IDs, 144 valid offspring, and 18 invalid offspring. The audit confirms the representation assignments, frozen parents, and original prompts. These records could initialize both arms without scoring or generating the probes again. That design needs 756 new requests and estimates the effect conditional on the historical probe sample. It combines older probe responses with new follow-ups. Both continuation arms should still be generated fresh and interleaved.

The frozen implementation uses fresh shared probes, costing 162 additional requests. This gives a new replication from probes through follow-up while keeping each pair's initial state identical. Experiments 2 and 3 logged roughly $0.0032 per request and Experiment 2 took roughly 3.2 seconds per slot on average. At that pace, plan for about $2.90–$2.95 and around 49 minutes for 918 requests, with a practical runtime range of 45–60 minutes before provider delays. Historical probes would save about $0.51 and roughly eight minutes. The frozen runner stops before the next reserve would exceed $5 in estimated charges. It cannot control the provider bill.

## Local validation and launch

Follow the [root README setup](../../../REPRODUCING.md#install-and-verify-offline) and run these commands from `code/` in the activated environment. All commands below except `run` are credential-free.

```bash
python -B -m examples.representation_evolve_paired.runner historical-audit
MPLBACKEND=Agg python -B -m unittest examples.representation_evolve_paired.test_paired
MPLBACKEND=Agg python -B -m examples.representation_evolve_paired.runner smoke \
  --output "$(mktemp -d)/exp6-smoke"
```

The frozen completed protocol is in the extracted `results/representation-evolve-paired/fresh-v1/` directory. Verify the published analysis offline:

```bash
python -B -m examples.representation_evolve_paired.runner analyze \
  --output results/representation-evolve-paired/fresh-v1
```

For a fresh paid run, set your own key as described in the [root README](../../../REPRODUCING.md#fresh-gemini-experiments) and prepare a separate run:

```bash
run="$PWD/../live-runs/paired-$(date +%Y%m%d-%H%M%S)"
python -B -m examples.representation_evolve_paired.runner prepare --output "$run" &&
python -B -u -m examples.representation_evolve_paired.runner run --output "$run"
```

Repeat the same `run` command to resume. Use `status --output "$run"` after the runner exits. Follow its console output while it runs. On completion, the runner audits the journal and saves CSVs, a summary, and four PDF/PNG figure pairs in `analysis/`. Each new run records attempts, call-9 states, locked winners, and held-out evaluations separately.
