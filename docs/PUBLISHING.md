# GRTM-DFA v1.0

## Software citation

Wen, J., Yu, Y., Li, Z., and Chen, X. GRTM-DFA (version 1.0) [Computer software]. GitHub. https://github.com/firewen/grtm-dfa/releases/tag/v1.0

## Associated manuscript

Jian Wen, Yang Yu, Zhengbo Li, Xiaofei Chen. *GRTM-DFA: Stable Full-Wavefield Forward Modeling of Microtremor H/V Spectral Ratios for Thick Soft Sediments and Low-Velocity Zones*.

## Verification

Download the source archive from the [GRTM-DFA v1.0](https://github.com/firewen/grtm-dfa/releases/tag/v1.0) release page. Extract it and run `python grtm.py verify` from the repository root. The verifier checks the file hashes in `MANIFEST.json`, the numerical modules shared by the three Fortran sources, the frequency grids and the archived acceptance decisions for 500 points.

The [reproduction guide](REPRODUCIBILITY.md) describes the included data and the scope of the validation. The [validation record](../VALIDATION.md) documents the original package tests. The source code is distributed under the [GNU AGPL v3](../LICENSE).
