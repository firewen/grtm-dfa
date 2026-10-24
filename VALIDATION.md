# Release-package validation

Executed on 2026-10-24, Windows, Python 3.10.8, GNU Fortran 15.2.0 (conda-forge gcc 15.2.0-18).
The source ZIP was extracted into a new directory whose path contains spaces; all commands ran against that copy, without imports or runtime data from the original research directories.

| Check | Result |
|---|---|
| SHA-256 manifest and identical numerical modules across three sources | Passed |
| Exact five-model frequency grids and 500 stored node/eta/non-nested acceptance reconstructions | Passed |
| Full-field and body-only executable builds | Passed |
| Five controller decision tests, including H/V cancellation hiding component error | Passed |
| New full-field M1, M3, M4 calculations at frequency index 0 | Passed raw SW/BW components and H/V, rtol=1e-6 |
| Custom two-layer model at 1 Hz with explicit N/eta | Completed with finite output; not independent physical validation |
| New M1 index-0 node/eta/non-nested convergence | Passed at N=32000, eta=1e-6 |
| Exhausted node budget | Correctly exited 1 and retained accepted=false |
| Invalid NaN damping | Correctly rejected before computation, exited 2 |
| Optional five-model reference plot | Generated successfully; initial preview visually checked |

M1 convergence returned `HV=1.3868955238487748` and `HV_RMS=0.9806832297107377`, matching the archived reference. The initial workspace regression found zero relative differences in the three tested SW/BW component triples and H/V differences at most 1.11e-16. Executable checks use a tolerance rather than claiming bitwise portability.

The package does **not** claim that all 500 frequencies were solved anew during packaging, that arbitrary models have complete mode sets, that the high-frequency independent Green-reference gap is closed, or that Linux/macOS execution has been tested here. Full archival acceptance was numerically replayed; new solver runs were the representative cases above. The reference data are paper evidence, not independently generated truth.

After these checks only this validation record and delivery metadata were added; the final manifest and ZIP were regenerated and checked again. Machine-readable results are in `validation_results.json`.

To repeat the executable checks after building:

```text
python -m unittest discover -s tests -v
python tests/regression.py
python grtm.py converge --model M1 --index 0 --output runs/recheck-m1
```
