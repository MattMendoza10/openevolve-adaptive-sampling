# Experiment 4 offline validation

Validated on macOS with Python 3.11.18 in a newly installed virtual environment. The package resolver and `pip check` succeeded. Validation also ran in a checkout-shaped copy containing the repository source and unpacked research archive, without the older development directories or the course-repository copy.

- 32 research tests passed. The existing worker, full-rewrite, and population suites added 47 passing regression tests.
- The offline smokes committed 3 Experiment 1 trials, 48 Experiment 2 slots, 12 Experiment 3 slots, and 12 Experiment 4 slots. The first smoke intentionally includes invalid responses. No Gemini requests were made.
- The historical analyses regenerated the checked statistics byte-for-byte. They also generated 2, 6, and 3 PDF/PNG figure pairs for Experiments 1, 2, and 3, respectively.
- The archived data checksum and individual file contents were verified. The supported reproduction commands reject original result directories as write targets.
- The four expected direct-objective parents passed modular verification. The two helper-mediated parents were inapplicable. All six explicit variants passed. Each eligible transformed variant matched 36 equivalence cases and eight active search cases.
- The starting fixture is `fixed-explore-11`, the lexicographically first archived ID whose three variants pass. The [full protocol](experiment4-protocol.json) freezes 360 slots, three seeds, one island, and the adaptive-versus-random held-out primary comparison.
- The 12-slot mock yielded 12 valid offspring, three valid locked held-out scores, and a generation-two admitted descendant in each strategy. In adaptive, the generation-one parent at slots 4 and 8 retained modular eligibility while explicit became inapplicable.
- Crash tests consumed an unconfirmed reservation without replay. They reapplied a saved response without sending it again. The spend-cutoff and quota tests verified both pre-dispatch refusal and preservation of a failed request slot.
- A separate [full-budget mock](full-budget-mock-audit.json) restarted in a new process after slot 180. It reached 360 unique simulated responses across nine runs and scored all nine locked winners held out. Its token counts, prices, and example fitness values are simulated.

The local protocol is ready for a live pilot pending authorization. The checks cover integration, accounting, and offline reproducibility. The live provider, long-run transform eligibility, and comparative effectiveness remain untested.
