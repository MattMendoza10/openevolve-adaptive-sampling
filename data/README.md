# Data and provenance

The published study archives are in [results/](../results/), with SHA-256 checksums and extraction instructions in the root README. The experiment code generates the 2D minimization landscapes deterministically from the documented seeds. Six initial minimizers and checksums live in [the parent fixtures](../code/examples/representation_evolve/parents/). Experiment 5 starts from [upstream OpenEvolve’s constructor](../code/examples/circle_packing/initial_program.py). No supplied solution coordinates are needed for mutation or analysis.

## Earlier reference-coordinate checks

These two source datasets are separate from all five Representation Evolve experiments. They were used in an earlier artifact verification and are kept for provenance.

- `alphaevolve-figure14-circles.json` preserves the published 26-circle coordinate array from Construction 1 in [DeepMind’s companion notebook, section B.12](https://github.com/google-deepmind/alphaevolve_results/blob/master/mathematical_results.ipynb). Google DeepMind’s [license](https://github.com/google-deepmind/alphaevolve_results/blob/main/LICENSE) applies. Source notebook SHA-256 at extraction was `2cce2543e48c89aa3e91614272a698a0147dd2548ea11cf92f1292b7435d38ff`.
- `openevolve-packing.json` records the community layout credited to [@yyh-sjtu in OpenEvolve issue #156](https://github.com/algorithmicsuperintelligence/openevolve/issues/156).

The independently generated layouts used for the final comparison are in the Experiment 5 archive’s `certificates/` directory.
