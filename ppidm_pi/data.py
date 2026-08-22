"""MIMIC-IV-ECG access. Nothing MIMIC-derived is shipped or redistributed here.

The manuscript's cohorts come from MIMIC-IV-ECG v1.0 linked to MIMIC-IV
laboratory events. That distribution requires credentialed PhysioNet access and
completion of CITI human-subjects training, and its data use agreement forbids
redistribution, so this repository ships no recordings, no derived cohort and no
checkpoints trained on them.

This module is therefore a documented boundary rather than a loader. It records
the linkage and split protocol so the contract is legible, and raises with a
pointer to ``docs/datasets.md`` if anyone tries to instantiate it.

The demo works around the boundary in two ways, neither of which is a substitute
for the cohort. ``ppidm_pi.simulate`` generates beats from the scaffold, which
needs no access at all. ``ppidm_pi.ecg`` ships 64 real beats from PTB-XL, an
open-access database under CC BY 4.0, so scaffold alignment can be measured on
hearts the scaffold did not generate; PTB-XL carries no electrolyte labels, so it
supports nothing downstream of a concentration.

See ``docs/reproducibility.md`` for what this repository can and cannot regenerate.
"""

from __future__ import annotations

MIMIC_IV_ECG_URL = "https://physionet.org/content/mimic-iv-ecg/"

# Appendix C, "Empirical Protocol". Recorded here so the protocol travels with
# the code even though the data does not.
PROTOCOL: dict[str, object] = {
    "primary_match_window_min": 60,
    "sensitivity_windows_min": (15, 30, 120),
    "split": "patient-level 80/10/10, stratified by analyte bin",
    "frozen_alternate_splits": ("temporal proxy by anchor_year_group", "care-unit shift"),
    "representations": ("fixed physical-time R-centred window",
                        "phase-resampled beat at L = 256"),
    "quality_cohorts": ("strict-clean", "variability-preserving"),
    "inference_unit": "patient",
    "nuisance": ("age", "sex", "heart rate", "renal function", "pH",
                 "co-measured electrolytes", "care unit", "signed ECG-lab delay"),
}

# Bin edges, in each analyte's own unit. Magnesium and calcium are mg/dL;
# potassium is mEq/L. The anchors that name each bin live in ppidm_pi.scaffold.
ELECTROLYTE_BINS: dict[str, dict[str, object]] = {
    "K+": {"edges": (3.5, 5.0), "unit": "mEq/L", "labels": ("low", "normal", "high")},
    "Ca2+": {"edges": (8.5, 10.5), "unit": "mg/dL", "labels": ("low", "normal", "high")},
    "Mg2+": {"edges": (1.7, 2.2), "unit": "mg/dL", "labels": ("low", "normal", "high")},
}


class ECGElectrolyteDataset:
    """Placeholder for the credentialed cohort. Instantiating it raises.

    Kept as an explicit, documented gap rather than a silent omission, so a
    reader can see exactly where the protected data would enter and what shape it
    would have: phase-resampled beats ``[12, 256]`` with an integer bin label.
    """

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "MIMIC-IV-ECG is not redistributed with this repository. Obtain it from "
            f"{MIMIC_IV_ECG_URL} under its data use agreement (credentialed access "
            "and CITI training required), then implement the linkage described in "
            "docs/datasets.md. The demo notebook needs none of this: it generates "
            "beats from the synthetic scaffold in ppidm_pi.scaffold."
        )
