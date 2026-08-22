# Data

**Nothing MIMIC-derived is shipped or redistributed here, and none of the
paper's cohorts are needed to run the demo.** One small open artifact *is*
shipped, and the difference matters: see "Real open beats" below.

## What the paper uses

MIMIC-IV-ECG v1.0, distributed by PhysioNet at
<https://physionet.org/content/mimic-iv-ecg/>, linked to MIMIC-IV laboratory
events. Access requires credentialed PhysioNet registration and completion of
CITI human-subjects training, and the data use agreement forbids redistribution.
The records are fully de-identified. Nothing derived from them is included here.

## The linkage and split protocol

Recorded in `ppidm_pi.data.PROTOCOL` so the contract travels with the code even
though the data does not.

| Item | Value |
|---|---|
| Primary matching window | closest eligible lab within +-60 min, after unit conversion and before analyte-range filtering |
| Sensitivities | +-15, +-30, +-120 min; before-only; after-only; signed delay as covariate; at most one ECG per patient per 24 h; one-to-one matching |
| Splits | patient-level 80/10/10, stratified by analyte bin |
| Frozen alternates | temporal proxy by `anchor_year_group`; care-unit shift |
| Representations | fixed physical-time R-centred window, and phase-resampled beat at `L = 256` |
| Quality cohorts | `strict-clean` (ectopy and misdetection filter, including a 20% RR-deviation rule) and `variability-preserving` |
| Inference unit | patient, with patient-clustered intervals |
| Nuisance set | age, sex, heart rate, renal function, pH, co-measured electrolytes, care unit, signed ECG-lab delay |

No patient appears in two splits, and every training-derived normalization,
covariance and threshold is fitted on the training split alone.

## Bins and units

Units are not interchangeable across analytes, and getting them wrong is an easy
mistake: magnesium is **mg/dL** throughout, not mEq/L.

| Analyte | Unit | Bin edges | Bin anchors | IQR |
|---|---|---|---|---|
| K+ | mEq/L | 3.5, 5.0 | 3.00 / 4.25 / 5.50 | 0.8 |
| Total Ca2+ | mg/dL | 8.5, 10.5 | 7.50 / 9.50 / 11.50 | 1.1 |
| Ionized Ca2+ | mmol/L | assay-specific | reference 1.20 | 0.14 |
| Mg2+ | mg/dL | 1.7, 2.2 | 1.40 / 1.95 / 2.50 | 0.4 |

Only the normal anchor is the midpoint of a bounded interval. The hypo and hyper
bins are open ended, so their anchors are prespecified modelling representatives.

## Real open beats: `data/ptbxl_beats.npz`

Sixty-four real 12-lead beats from PTB-XL, an open-access database released
under CC BY 4.0, are committed to this repository. Redistribution is permitted
with attribution, so the demo needs no network and no credentials.

They exist to break a circularity. Every synthetic signal here comes out of
`ppidm_pi.scaffold`, so any plausibility measured on it is guaranteed by
construction; the scaffold cannot fail its own test. The PTB-XL beats are the
one place in this repository where it could.

What they show, computed in the notebook and asserted in `tests/test_ecg.py`:

| Quantity | Value |
|---|---|
| Mean `Pi` against the canonical scaffold | about 0.147 |
| Isotropic null at rank one, `1/L` | 0.0039 |
| Null excess | about +0.143 |
| Best leads | II, aVF, aVR |
| Worst lead | V2 |
| `Pi` after a quarter-beat phase error | about 0.013 |

The ordering is what a single rotating dipole predicts: McSharry's generator
produces one scalar trajectory, so it describes the frontal-plane limb leads
better than the precordial leads, which sit close enough to the heart to see
local rather than summed activity.

**What they cannot show.** PTB-XL carries no serum electrolyte measurements, so
it supports no claim whatsoever about concentration inference, closure slopes,
identifiability or selective risk. It is evidence that the scaffold represents
real ECG morphology above chance. It is not evidence for anything the paper
concludes, and the paper does not cite it. Provenance, selection and
preprocessing are in [`../data/README.md`](../data/README.md); the artifact is
rebuilt by `python scripts/build_ptbxl_beats.py`.

## What the demo uses instead

`ppidm_pi.simulate.simulate_cohort` builds beats from the scaffold plus a
residual. It is not a stand-in for MIMIC and no number produced from it appears
in the paper. It exists so the code can be exercised end to end without
credentialed access.

One detail matters there. The scaffold's own root-mean-square is about 0.029,
while the VP-SDE adds noise of scale `sigma_t* = 0.707` at the reconstruction
time, roughly fifty times larger. `simulate_cohort` standardizes by default for
that reason; without it the Tweedie reconstruction is essentially pure noise and
Pi collapses onto its isotropic null, which reads as a scaffold failure when it is
really a units mistake.

## If you have access

`ppidm_pi.data.ECGElectrolyteDataset` marks where the cohort would enter. It
raises on instantiation by design. Implementing it means producing
phase-resampled beats of shape `[12, 256]` with an integer bin label, following
the protocol table above.
