# Saved results

- `dev/` contains 12 completed runs used to compare fixed mixes and set the targets. Each development task used two run seeds.
- `calibration.json` records the chosen targets and fixed mixes.
- `test/coverage/` contains nine completed held-out runs, covering stock OpenEvolve, the stagnation rule, and DQN for seeds 21, 22, and 23. Each run used 100 candidate evaluations. An interrupted exploratory run falls outside this matched comparison.
- `simulator-diagnostics.json` records simulator checks for the frozen policies. The simulator scores use a different objective from the live task.
- `figures/` contains figures exported from these results.

The run summaries and traces retain measurements, mix choices, and program lineage identifiers. Prompts, generated programs, environment settings, private logs, and credentials are outside this result export. Run new live experiments in a separate directory.
