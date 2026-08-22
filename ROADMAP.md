# Roadmap

## Pending: the E0 to E6 artifact bundle

The manuscript's data-availability statement commits to depositing the executable
E0 to E6 rerun code, irreversible split hashes, preprocessing configuration,
checkpoints, patient-level bootstrap and profile outputs, and the exact table and
figure source data. **That bundle is not in this release**, and its absence is
recorded as a submission blocker in the manuscript itself.

Everything it needs is protected: MIMIC-IV-ECG is distributed under a data use
agreement requiring credentialed access and forbidding redistribution, so the
bundle cannot simply be attached to this repository. Until it is deposited, the
numerical results can be checked for internal consistency, which
`tests/test_paper_numbers.py` does, but not independently regenerated.

The artifact directory contract is already specified on the manuscript side
(`artifacts/bmb_v1/` with a manifest, cohort, configs, checkpoints, predictions,
scaffolds, metrics, statistics, tables, figures and logs).

## Pending: the fitted potassium correction basis

The one accepted residual update, the rank-two potassium reduced-rank spline, is
not released here. The manuscript's refinement figure does not draw the fitted
basis for exactly this reason.

## Planned

- A worked E1 example on a public surrogate dataset, so the audit gates can be
  exercised end to end without credentialed access.
- Whitened Pi and `I_Sigma` against an estimated residual covariance in the demo,
  rather than the isotropic reference.
- Exact-version environment locks alongside the current floor pins.

## Out of scope

- Redistribution of MIMIC-IV-ECG, or of any cohort derived from it.
- Checkpoints trained on protected records.
- Public checkpoints or copied metrics from external methods. The manuscript
  compares only against methods retrained on the identical split, and published
  numbers are never copied into its tables.
- A general selective-prediction claim. One accepted residual update on one
  analyte is not a method claim, and the repository does not present it as one.
