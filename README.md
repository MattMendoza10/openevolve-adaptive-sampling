# Rewrite to Evolve

**Which equivalent version of a program gives an LLM the best chance of improving it?**

Matthew Mendoza and Ivan Perez · CS 5390, AI for Scientific Discovery · The University of Texas at El Paso

[Poster PDF](poster/representation-evolve-poster.pdf) · [Report PDF](report/mendoza-perez_representation-evolve_2page_report.pdf) · [Reproduction guide](REPRODUCING.md)

## Paper and reproduction target

Novikov et al.’s AlphaEvolve combines LLM code edits, automated evaluation, and an evolutionary archive. It discovered faster matrix multiplication algorithms and improved mathematical constructions. We targeted Figure 14 (left), Appendix B.12, which maximizes the sum of radii of 26 disjoint circles inside a unit square. Starting from OpenEvolve’s upstream starter, our best independently certified sum was **2.629254**, **0.218% below** the published **2.635** bound. We used one model, one island, and 20 mutation attempts per packing run. AlphaEvolve used a distributed model ensemble. [AlphaEvolve paper](https://arxiv.org/abs/2506.13131) · [Packing results by seed](results/experiment-5.md)

## Implementation

We use Python, OpenEvolve 0.4.1, and Gemini 3.5 Flash-Lite at temperature 0.7 with a 4,096-token output cap. Deterministic AST-guided edits produce original, modular, and explicit forms. The runner checks their behavior on fixtures before selecting a form to send to Gemini. ERS commits after initial probes. A-ERS updates an upper confidence bound after each attempt. Experiments 1–3 and 6 use fixed parents, and Experiments 4–5 use OpenEvolve’s live MAP-Elites archive.

The minimization benchmark uses generated 2D landscapes, a 64-query budget, and fitness based on mean objective value at returned points. Final winners are scored on separate held-out landscapes in Experiments 2–4 and 6. The packing benchmark scores the independently certified radius sum. [Protocol and metric details](REPRODUCING.md#implementation-and-limits)

## Results

| Experiment | Attempts | Main finding |
| --- | ---: | --- |
| 1 · Source form | 180 | Modular had **50.1%** higher mean positive gain than original. [Figure](results/figures/stage1-paired-gain.pdf) |
| 2 · Probe selection | 2,160 | The selected form’s mean gain fell **33.8%** after probing. [Figure](results/figures/stage2-ers-decisions.pdf) |
| 3 · Fixed-parent adaptation | 540 | A-ERS scored **5.21%** higher than historical ERS on held-out fitness. Its search lead preceded adaptation. [Figure](results/figures/stage3-paired-and-postprobe.pdf) |
| 4 · Live minimization | 360 | Adaptive scored **5.56% below random** on held-out fitness. [Figure](results/figures/stage4-evolution.pdf) |
| 5 · Live circle packing | 180 | Adaptive scored **13.72% above standard** and **10.72% above random**. Paired intervals crossed zero. [Figures](results/figures/stage5-packing-performance.pdf) · [Layouts](results/figures/stage5-certified-layouts.pdf) |
| 6 · Shared probes | 918 | A-ERS scored **7.02% higher** than ERS on held-out fitness after identical probes. The parent-level 95% bootstrap interval for the difference was **[0.00021, 0.07518]**. [Tables and figures](results/experiment-6/) |

Across **4,338 actual mutation attempts**, source form affected mutation quality. The controlled Experiment 6 result supports adaptive selection for the six tested minimization parents. The live experiments leave its benefit in multigenerational search uncertain.

## Repository layout

| Path | Contents |
| --- | --- |
| [code/](code/) | Pinned OpenEvolve source, runners for all six experiments, evaluators, and tests |
| [data/](data/) | Benchmark generation and reference-coordinate provenance |
| [results/](results/) | Saved journals, checksums, result tables, and figures |
| [poster/](poster/) · [report/](report/) | Course submission PDFs |
| [LICENSE](LICENSE) | Apache-2.0 license |

## Install and verify offline

Use Python 3.11 (tested with 3.11.18), Git, Bash, and a laptop CPU. Allow about 1 GB of disk space. Installation needs package-index access. The quick check uses no Gemini key.

```bash
git clone https://github.com/MattMendoza10/openevolve-adaptive-sampling.git
cd openevolve-adaptive-sampling
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r code/requirements.txt -e ./code
cd code
PYTHONHASHSEED=0 MPLBACKEND=Agg python -B -m examples.representation_evolve_circle_packing.runner smoke \
  --output "$(mktemp -d)/packing-smoke"
```

The [reproduction guide](REPRODUCING.md) explains how to verify and extract the archives, regenerate all six analyses offline, and start or resume fresh Gemini runs. Fresh runs require your own API key. Recorded live runs took about 10–115 minutes each and cost an estimated $0.57–$6.94 per experiment.

## References and acknowledgements

[AlphaEvolve](https://arxiv.org/abs/2506.13131) · [OpenEvolve](https://github.com/algorithmicsuperintelligence/openevolve) · [MAP-Elites](https://arxiv.org/abs/1504.04909) · [Upper confidence bounds](https://doi.org/10.1023/A:1013689704352)

Prepared for Prof. Nan Jiang’s CS 5390 course at UTEP. Thanks to the OpenEvolve contributors.
