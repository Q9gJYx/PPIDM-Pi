"""PPIDM-Pi: auditing and refining partial-physics models with the Plausibility Index.

Reference implementation for "Auditing and Refining Partial-Physics Models:
Scaffold Adequacy, Local Identifiability and ECG-Based Electrolyte Inference".

The package is organized around the manuscript's own argument rather than around
a training pipeline:

- ``scaffold``    the executable forward model, closure then fixed generator
- ``plausibility`` Pi, its finite-rank and whitened forms, and the matched nulls
- ``geometry``    tangent, alignment, Fisher information, projective separation
- ``admissible``  residual localization and the constrained closure update
- ``diffusion``   VP-SDE, the PPIDM objectives, the two-stage Pi bridge
- ``selective``   abstention, selective risk and normalized AURC
- ``nets``        a small score network and classifier, not specified by the paper
- ``simulate``    synthetic cohorts for the demo; no substitute for MIMIC
- ``ecg``         64 open PTB-XL beats, so the audit can be pointed at real hearts
- ``data``        the MIMIC-IV-ECG boundary; nothing is redistributed

``scaffold``, ``geometry``, ``admissible``, ``selective``, ``simulate`` and ``ecg`` are
NumPy and SciPy only. ``plausibility``, ``diffusion`` and ``nets`` need torch, and
are loaded lazily, so

    import ppidm_pi.scaffold

works in an environment with no torch installed at all. That is what lets
``scripts/scaffold_geometry.py`` regenerate every Appendix B number without a
deep-learning install. The lazy names still resolve normally on first use:
``ppidm_pi.plausibility_index`` imports torch at that moment, not at import time.
"""

import importlib
from typing import Any

__version__ = "1.0.0"

from .admissible import (
    ReducedRankSpline,
    check_membership,
    localization_shares,
    nominate,
    phase_windows,
    update_closure,
    width_matched_null,
)
from .ecg import LEADS, load_ptbxl_beats, ptbxl_metadata
from .geometry import (
    convergence,
    direction_change,
    feature_slope,
    features,
    fisher,
    fisher_anisotropic,
    lobe_energy_budget,
    lobe_reference,
    projective_geometry,
    tangent,
    tangent_geometry,
)
from .scaffold import (
    ANALYTES,
    ANCHORS,
    HEART_RATE,
    L,
    angular_frequency,
    bin_scaffolds,
    canonical_waveform,
    closure,
    lobe_contribution,
    scaffold_at,
    waveform,
    wrap_pi,
)
from .selective import (
    COVERAGE_GRID,
    abstain,
    aurc,
    entropy_confidence,
    fuse,
    macro_error,
    risk_coverage,
    selective_risk,
    threshold_for_coverage,
)
from .simulate import bin_concentrations, simulate_cohort

# Names that live in torch-backed modules. Resolved on first attribute access
# (PEP 562) so that importing the package, or any NumPy-only submodule of it,
# never imports torch.
_LAZY = {
    "plausibility": (
        "as_scaffold", "cos2", "empirical_null_excess", "isotropic_null",
        "multibeat_plausibility", "null_excess", "plausibility_index",
        "plausibility_per_lead", "plausibility_subspace", "plausibility_whitened",
        "project", "projective_distance", "residual", "subspace_projector",
    ),
    "diffusion": (
        "DEFAULTS", "VPSDE", "ancestral_sample", "cache_pi_weights", "physics_loss",
        "ppidm_loss", "ppidm_pi_loss", "reconstruct", "score_matching_loss",
        "tweedie_denoise",
    ),
    "nets": ("BinClassifier1d", "ScoreNet1d"),
}
_LAZY_NAMES = {name: module for module, names in _LAZY.items() for name in names}


def __getattr__(name: str) -> Any:
    module = _LAZY_NAMES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(f".{module}", __name__), name)
    globals()[name] = value          # cache, so this runs once per name
    return value


def __dir__() -> list[str]:
    return sorted(set(__all__) | set(_LAZY_NAMES))


__all__ = [
    "__version__",
    # scaffold, eq:implemented-scaffold through eq:closure-rules
    "ANALYTES",
    "ANCHORS",
    "HEART_RATE",
    "L",
    "angular_frequency",
    "bin_scaffolds",
    "canonical_waveform",
    "closure",
    "lobe_contribution",
    "scaffold_at",
    "waveform",
    "wrap_pi",
    # geometry, Appendix B and eq:fisher
    "convergence",
    "direction_change",
    "feature_slope",
    "features",
    "fisher",
    "fisher_anisotropic",
    "tangent_geometry",
    "lobe_energy_budget",
    "lobe_reference",
    "projective_geometry",
    "tangent",
    # plausibility, eq:pi-def through eq:multibeat
    "as_scaffold",
    "cos2",
    "empirical_null_excess",
    "isotropic_null",
    "multibeat_plausibility",
    "null_excess",
    "plausibility_index",
    "plausibility_per_lead",
    "plausibility_subspace",
    "plausibility_whitened",
    "project",
    "projective_distance",
    "residual",
    "subspace_projector",
    # admissible set and residual localization, eq:admissible-set, eq:residual-localization
    "ReducedRankSpline",
    "check_membership",
    "localization_shares",
    "nominate",
    "phase_windows",
    "update_closure",
    "width_matched_null",
    # diffusion, Appendix A and eq:ppidm-pi-loss
    "DEFAULTS",
    "VPSDE",
    "ancestral_sample",
    "cache_pi_weights",
    "physics_loss",
    "ppidm_loss",
    "ppidm_pi_loss",
    "reconstruct",
    "score_matching_loss",
    "tweedie_denoise",
    # selective prediction, eq:aurc
    "COVERAGE_GRID",
    "abstain",
    "aurc",
    "entropy_confidence",
    "fuse",
    "macro_error",
    "risk_coverage",
    "selective_risk",
    "threshold_for_coverage",
    # implementation choices, not specified by the paper
    "BinClassifier1d",
    "ScoreNet1d",
    # synthetic cohorts for demos; the paper specifies no generative model
    "bin_concentrations",
    "simulate_cohort",
    # real open beats (PTB-XL, CC BY 4.0); not the paper's cohort
    "LEADS",
    "load_ptbxl_beats",
    "ptbxl_metadata",
]
