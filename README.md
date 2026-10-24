# GRTM-DFA

CPU forward modelling of Rayleigh/Love dispersion and diffuse-field horizontal-to-vertical spectral ratios (HVSR) in solid, isotropic layered media.

[中文说明](README.zh-CN.md) · [Numerical conventions](docs/NUMERICS.md) · [Reproduction scope](docs/REPRODUCIBILITY.md)

Repository: [firewen/grtm-dfa](https://github.com/firewen/grtm-dfa) (currently private; access requires authorization).

This source snapshot accompanies the manuscript identified in `PROVENANCE.json`.
It freezes the **20 October 2026 pure GRTM implementation**, including internal-anchor mode recovery, scale-invariant modal weights and midpoint body-wave integration. The package label is `paper-snapshot-20261024`; it is a local release candidate, not a published version or DOI.

## Quick start

Python 3.9+ is sufficient for verification and the command-line wrapper. Building also requires GNU Fortran with OpenMP. The original paper environment used GNU Fortran 15.2; see `VALIDATION.md` for this package's actual checks. NumPy is not needed by the wrapper. Matplotlib is needed only for the optional plot.

Run these commands from the extracted `grtm-dfa` directory, on Windows PowerShell or a POSIX shell:

```text
python grtm.py verify
python grtm.py build
python grtm.py run --model M1 --index 0 --output runs/m1-first
```

If GNU Fortran is not on PATH, pass its executable explicitly:

```text
python grtm.py build --compiler /path/to/gfortran
```

The build uses `-O3 -ffp-contract=off -ffree-line-length-none -fopenmp`; it deliberately omits the original machine's `-march=native`. Each standalone source is compiled in its own directory, avoiding module-file collisions. Put the compiler's runtime libraries on PATH when using Windows distributions that need them.

`run` selects an exact archived frequency and its accepted N/eta budget by default, computes the full field anew, and writes a comparison against the archived result. It does **not** establish new convergence. Outputs include `hvsr.txt`, modal/dispersion text files, `result.json`, `comparison.json`, and logs. Output directories must be new, preventing accidental reuse of stale files.

## Body-wave convergence

```text
python grtm.py converge --model M1 --index 0 --output runs/m1-converged
```

The controller computes the surface contribution once, then doubles body-wave nodes from 8,000, requires two consecutive passes, performs a `floor(1.3N)+1` non-nested check, and compares successive damping levels `1e-5`, `1e-6`, `1e-7`. It checks raw body components, total components and H/V. Acceptance is conditional on the computed surface-mode set. A budget limit or failed damping test produces a nonzero exit and an unaccepted record, not a silently accepted curve.

`--max-nodes` limits the doubling grid (default 32,768,000); a non-nested check can use up to 1.3 times that number plus one. Difficult frequencies can take substantial time. `convergence.json` preserves completed traces. See [the exact protocol](docs/NUMERICS.md).

Models may be specified as `M1`…`M5` or by full names. `--index` is zero-based, 0…99; `--modes` defaults to 1,000 per wave type. `--threads` sets OpenMP threads for the full-field executable; the body-only controller evaluates one frequency at a time. `run` also accepts explicit `--nodes` and `--eta`.

## Custom models

For your own model, supply a JSON object with a `name` and `layers` in SI units,
as illustrated by `models/custom_example.json`. The final row is the halfspace.
An arbitrary frequency has no automatic paper reference budget:

```text
python grtm.py run --model-file models/custom_example.json --frequency 1 --nodes 32000 --eta 1e-6 --output runs/custom-fixed
python grtm.py converge --model-file models/custom_example.json --frequency 1 --output runs/custom-converged
```

The same `--frequency` option can be used with a built-in `--model M1`…`M5`.
Custom models require their own modal and physical validation; the packaged
reference acceptance does not automatically extend to them.

## Plot archived results without solving

```text
python -m pip install -r requirements-plot.txt
python plot_reference.py --output runs/reference.png
```

The five-panel plot is a visualization of the supplied accepted numerical table, not a rerun of all manuscript figures. It separates surface, body and total H/V.

## Contents

| Path | Purpose |
|---|---|
| `src/grtm_hvsr.f90` | Frozen numerical source, unchanged bytes |
| `src/full_driver.f90` | Same numerical modules; explicit N/eta, exact frequencies, precise output |
| `src/body_driver.f90` | Same modules; body-only convergence driver |
| `grtm.py` | Portable build/run/controller/verification entry point |
| `models/` | Five physical models, original inputs and exact 100-point grids |
| `reference/accepted.csv` | 500 accepted results and numerical diagnostics |
| `reference/convergence_history.json` | Numerical histories used to reconstruct all acceptance checks |
| `PROVENANCE.json` | Original relative paths, source hashes and extraction rules |
| `MANIFEST.json` | SHA-256 hashes of all release files except itself |
| `tests/` | Controller decision tests and executable regression checks |

The portable controller is newly packaged software. The Fortran numerical modules are unchanged. The verifier replays stored evidence; it does not rerun all 500 frequencies. See [validation](VALIDATION.md) for what was actually executed.

## Scope and attribution

The package covers elastic solid-layer CPU calculations. It does not claim a general fluid model, layer-dependent viscoelastic Q, GPU support, complete modal-root enumeration for arbitrary models, or a full-band independent exact Green-function reference. The manuscript's nominal 10-mode/500-node comparison is a different budget from the accepted full-band reference.

The existing project `LICENSE` (GNU AGPL version 3) is included unchanged. No external HV-DFA/disba/SASEM implementation, third-party executable, field waveform, or unpublished manuscript is distributed here. Dependencies must be obtained separately. The manuscript's attribution to these comparison methods remains relevant; they are not runtime dependencies of this package.

Author names, final article title and DOI were not supplied as release metadata. They are intentionally not invented. Before a public version is cited, complete the items in [publication preparation](docs/PUBLISHING.md). A private repository is not a publicly accessible or DOI-bearing archive.
