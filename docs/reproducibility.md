# Reproducibility status

This page states plainly what this repository can regenerate and what it cannot.

## Regenerated exactly, with no data and no network

| Result | How | Check |
|---|---|---|
| Appendix B tangent geometry: `J`, `A`, convergence spreads, `J/\|\|t\|\|^2` | `python scripts/scaffold_geometry.py` | `--check` verifies every reported value against the copy released with the manuscript |
| Lobe energy budget, `\|\|t\|\|^2 = 0.211784`, R:T ratios 26.9 and 2.60 | same script | `tests/test_geometry.py` |
| Projective separation `d_P`, rank-two projector distances, the exact K+ degeneracy | same script | `tests/test_geometry.py` |
| Lobe alignment constants 1, 1/3, 0 and 1, 3/5, 0 | same script | `tests/test_geometry.py` |
| Scaffold-direction change under a fixed parameter error | same script | `tests/test_geometry.py` |
| Every proposition: the cosine identity, degeneracy bound, `E[Pi_S] = r/L`, multibeat identities, permutation invariance | `pytest` | `tests/test_plausibility.py` |
| The unit-SNR time `t* = 0.258960` | closed form | `tests/test_diffusion.py` |
| AURC of eq:aurc, recomputed from the four printed risks in all nine rows | `pytest` | `tests/test_selective.py` |

The comparison is numeric, not byte-wise. The report prints several quantities
that are zero in exact arithmetic: the finite-difference convergence spreads, the
potassium sharpness slope, and the rank-two projector distance for potassium.
Those land wherever a given BLAS and SciPy build's roundoff puts them, around
1e-11, so `--check` treats anything below 1e-9 as the same analytic zero and
compares everything else to a relative 1e-6. The smallest value the manuscript
reports is A = 0.000248 for calcium, five orders of magnitude above that floor.

## Checked against real data the scaffold did not generate

Every item above is computed on signals produced by the scaffold itself, so it
verifies the implementation rather than the model: a scaffold cannot fail its own
test. One check is different.

| Result | How | Check |
|---|---|---|
| The scaffold clears the isotropic null on 64 real 12-lead beats, excess about +0.143 against 1/L = 0.0039 | `python scripts/smoke_test.py` | `tests/test_ecg.py` |
| Frontal limb leads score highest, V2 lowest, as a single-dipole model predicts | same | `tests/test_ecg.py` |
| A quarter-beat phase error collapses Pi back toward the null | same | `tests/test_ecg.py` |

The beats come from PTB-XL under CC BY 4.0 and ship in `data/ptbxl_beats.npz`;
see [`../data/README.md`](../data/README.md). They carry no electrolyte
measurements, so they bear on scaffold adequacy only and on nothing the paper
concludes. The paper does not use PTB-XL and this is not a reproduction of any
result in it.

## Checked for internal consistency, not regenerated

`tests/test_paper_numbers.py` mirrors the numeric relations of the manuscript's
own audit script. It confirms that the published tables agree with each other and
with the relations the text states: every `e` follows from its profile width,
every half-width clears both the Gaussian floor and the local information bound,
one `kappa` near 2 covers all seven rows, the localization shares sum to one while
their width-matched nulls do not, each E1 gate and each E4 decision is a
deterministic function of its own columns, and the cohorts nest as claimed.

This is a real check, and it is the one a reader can perform without credentialed
access. It is not a reproduction of the experiments.

## Not reproducible here

Everything measured on MIMIC-IV-ECG:

- Table 1, cohort composition
- Table 2, held-out closure adequacy and inverse diagnostics
- Table 3's profile widths as measurements, as opposed to the arithmetic relating them
- Table 4, sequence representations
- Table 5, residual refinement decisions
- Table 6, residual localization shares
- Table 7, robustness and attribution
- Table 8, selective risk
- Figures 3 and 5 through 8

These require credentialed access to protected patient records. **No number from
any of them is recomputed, estimated or simulated in this repository.** Where a
published value appears in the code it is used to check an implementation against
the paper, never to stand in for a measurement.

## What is still owed

The manuscript's data-availability statement commits to depositing the executable
E0 to E6 rerun code, split hashes, preprocessing configuration, checkpoints,
patient-level bootstrap and profile outputs, and the exact table and figure source
data. That bundle is not in this release. Until it is, the numerical results can
be checked for internal consistency, as above, but not independently regenerated.
See `ROADMAP.md`.

The fitted potassium correction basis is part of that gap. The manuscript notes
that it is not drawn in the refinement figure precisely because the release
artifact is not yet present.
