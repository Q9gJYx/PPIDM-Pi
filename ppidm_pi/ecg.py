"""Real 12-lead beats, for checking the scaffold against something it did not generate.

Every other signal in this repository comes out of :mod:`ppidm_pi.scaffold`, which
makes any plausibility computed on it circular: the scaffold aligns with its own
output by construction. This module ships a small open cohort so the audit can be
pointed at real hearts.

The beats come from PTB-XL (Wagner et al. 2020), an open-access 12-lead database
distributed under CC BY 4.0. Sixty-four pristine normal-sinus records, one per
patient, are reduced to one median beat each on the scaffold's own grid. See
``data/README.md`` for provenance and ``scripts/build_ptbxl_beats.py`` for the
exact selection and preprocessing.

This is emphatically **not** the paper's cohort. PTB-XL carries no electrolyte
measurements, so it can say whether the scaffold represents real ECG morphology
at all; it cannot say anything about concentration inference. The paper's
empirical claims rest on MIMIC-IV-ECG, which is credentialed and not
redistributable. See :mod:`ppidm_pi.data`.
"""

from __future__ import annotations

import json
import os

import numpy as np

__all__ = ["LEADS", "artifact_path", "load_ptbxl_beats", "ptbxl_metadata"]

LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")

_PKG = os.path.dirname(os.path.abspath(__file__))
# The artifact lives in the repository's data/ directory, alongside its README.
# A packaged copy inside ppidm_pi/data/ is checked first so a wheel build that
# chooses to vendor it also works, and the working directory is checked last for
# the case where the package is imported from somewhere else entirely.
_CANDIDATES = (
    os.path.join(_PKG, "data", "ptbxl_beats.npz"),
    os.path.join(os.path.dirname(_PKG), "data", "ptbxl_beats.npz"),
    os.path.join(os.getcwd(), "data", "ptbxl_beats.npz"),
)


def artifact_path() -> str:
    """Absolute path to the shipped beats, or raise saying how to rebuild them."""
    for candidate in _CANDIDATES:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(
        "ptbxl_beats.npz was not found in any of:\n  "
        + "\n  ".join(_CANDIDATES)
        + "\nIt ships in the repository's data/ directory. If you installed from a "
        "wheel rather than a clone, rebuild it with "
        "`python scripts/build_ptbxl_beats.py` from a checkout."
    )


def _load() -> dict:
    with np.load(artifact_path(), allow_pickle=False) as bundle:
        return {k: bundle[k] for k in bundle.files}


def load_ptbxl_beats(with_ids: bool = False) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Return the shipped cohort as ``[64, 12, 256]`` float64 in millivolts.

    Index 0 of the last axis is the R peak, matching the scaffold's phase
    convention (the McSharry generator integrates from theta = 0, where the R
    lobe sits). Each lead is DC-removed. Beats are stored as int16 with a
    per-record scale, which round-trips to within 2e-8 of the float64 originals.

    Parameters
    ----------
    with_ids:
        Also return the PTB-XL ``ecg_id`` of each beat, so a reader can look the
        record up on PhysioNet.
    """
    bundle = _load()
    beats = bundle["beats"].astype(np.float64) * bundle["scale"].reshape(-1, 1, 1)
    return (beats, bundle["ecg_id"]) if with_ids else beats


def ptbxl_metadata() -> list[dict]:
    """Per-beat record metadata: ``ecg_id``, ``patient_id``, ``age``, ``sex``, ``strat_fold``."""
    return list(json.loads(str(_load()["meta"])))
