# Numerical conventions and limits

## Model units

`models.json` and `layers.csv`: `(thickness_m, Vp_m/s, Vs_m/s, density_kg/m3)`.
The final row is an elastic halfspace; its zero thickness is a sentinel.
The legacy Fortran input uses `index, top_depth_km, density_g/cm3, Vs_km/s, Vp_km/s`.
The portable wrapper generates the latter using the original input header.

## Green components and H/V

Triples in the wrapper and reference are `(Hpsv, Hsh, Vpsv)` with **single-horizontal** components. Surface and body triples are added component-wise. With the implementation's Fourier-sign convention these imaginary components are negative; their ratio is positive.

```text
H_single = Hpsv + Hsh
HV       = sqrt(2 * H_single / Vpsv)
HV_RMS   = HV / sqrt(2)
```

`full_driver` writes `greens.bin` as eleven native-endian float64 arrays. For a single frequency the positions are: SW-HV, BW-HV, total-HV, SW single-horizontal sum, SW vertical sum, Rayleigh single-horizontal, Love single-horizontal, Rayleigh vertical, body Hpsv, body Hsh, body Vpsv. The wrapper reads binaries produced locally by the same build. Text files are the portable exchange format; archived binaries are not shipped.

The legacy column names `ImG11_pihalf` and `ImG33` refer to **surface-wave** sums in `hvsr.txt`, not the total field. The last three columns contain body components. Do not add surface terms twice.

## Convergence decisions

For every comparison, relative change is `max(abs(new/old - 1))` over components. H/V is checked separately. Surface contributions remain fixed while body budgets change.

1. At fixed eta, start at N=8000 and double N. Require two consecutive changes no greater than 1e-4 for body components, total components and total H/V.
2. Compare the accepted doubling grid with `floor(1.3*N)+1` midpoint nodes; all three metrics must again be at most 1e-4. A failed non-nested check continues doubling.
3. Repeat at eta=1e-5, 1e-6 and, if necessary, 1e-7. Accept the lower eta only when the relative changes are at most 5e-3 (body), 1e-3 (total components) and 1e-4 (total H/V).
4. The newly packaged controller also applies the non-nested test to the upper-eta sequence. The archived paper acceptance requires it at the accepted lower eta; therefore this wrapper can be stricter and use more calls than the historical scheduler.

Failure at the node cap or minimum eta exits with an unaccepted result. The non-nested call is allowed to exceed `--max-nodes` by a factor of 1.3 plus one. The command does not extrapolate the zero-damping limit or certify modal completeness. `--modes` controls a finite cap, and the package retains the paper's bounded search and adaptive-first refinement.

The controller clears inherited GRTM/OMP settings, uses classic (Xi-off) search, disables frequency-root seeds and body caching, enables exact scalar reuse, and specifies N/eta explicitly. Body caching remains disabled to avoid excessive memory at high N.

The standalone frozen `src/grtm_hvsr.f90` retains historical defaults. The supported packaged entry point compiles `full_driver.f90` instead, whose numerical modules are identical and whose main program makes the budget explicit.

## Unsupported interpretations

The supplied models and checks concern elastic solid media. Global complex-frequency damping is a numerical regularizer, not a layer-dependent material-Q law. The wrapper does not enable the experimental Q or Xi paths. Internal stability is not an independent physical truth test; the external validation in the manuscript covers specified models/frequencies rather than every possible model and frequency.
