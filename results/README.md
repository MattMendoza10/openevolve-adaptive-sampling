# Experimental records

Use the [offline quick start](../REPRODUCING.md#install-and-verify-offline) to verify checksums and extract these archives beneath `code/`. The repository deliberately stores packed journals so browsing the published tree does not require thousands of small files.

| Archive | Runs and contents | Regenerated output |
| --- | --- | --- |
| `experiments-1-3.tar.gz` | `results/representation-evolve/stage1-pilot`, `stage2-selection`, `stage3-adaptive`. Original fixed-parent mutation journals, evaluation traces, prepared variants, saved analyses, and sealed protocols where applicable. | Experiment 1 gain tables and parent contrasts; Experiment 2 choices, performance, parent contrasts and plots; Experiment 3 paired contrasts, allocations and plots. |
| `experiment-4.tar.gz` | `results/representation-evolve/stage4-frozen`. Full live evolutionary mutation journal, locked winners, held-out results, and frozen protocol. | Completion audit, per-run and paired tables, search trajectories, eligibility and lineage figures. |
| `experiment-5.tar.gz` | `results/representation-evolve-circle-packing/live`. Full circle-packing journal, locked winners, certified geometry and frozen protocol. | Completion audit, per-run and paired tables, certified trajectories and layouts. |
| `experiment-6.tar.gz` | `results/representation-evolve-paired/fresh-v1`. Full shared-probe and interleaved continuation journal, sealed protocol, locked winners, and fresh held-out results. | Audit, matched comparisons, parent bootstrap intervals, search progress and allocation plots. See the [saved summary and figures](experiment-6/). |

The archives preserve sealed files, original bytes and timestamps needed by the audits. Historical metadata inside some records includes capture-machine paths. The reproduction entry points resolve the archived inputs relative to this checkout. Temporary process logs, locks, and PIDs are outside the active package. The separate [figures](figures/) are original vector outputs selected for quick browsing.

The [Experiment 5 companion summary](experiment-5.md) describes first feasibility and subsequent certified gains, with the [per-run CSV](packing-feasibility-by-run.csv) and [paired sensitivity CSV](packing-paired-sensitivity.csv).
