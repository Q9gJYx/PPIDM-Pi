"""Synthetic cohorts drawn from the scaffold, for demos and tests.

**The manuscript does not specify this generative model.** Its cohorts are real
MIMIC-IV-ECG recordings, and nothing here stands in for them. What this module
provides is a way to exercise the code without credentialed data: beats built as
scaffold plus residual, which is the decomposition of eq:decomposition read as a
simulator rather than as an audit.

The residual model is a deliberate choice with two parts, because that is what
makes the audit interesting:

- an *unstructured* part, independent of concentration, which the scaffold
  correctly refuses to explain;
- an optional *structured* part, varying with concentration and confined to one
  phase window, which is exactly the omitted mechanism E4 is designed to detect
  and eq:residual-localization is designed to locate.

Setting ``residual_gain`` to zero gives a cohort the scaffold explains perfectly,
which is useful for checking that Pi saturates and that null excess is large.
"""

from __future__ import annotations

import numpy as np

from .scaffold import ANALYTES, ANCHORS, BIN_ORDER, L, scaffold_at


def bin_concentrations(analyte: str, n: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Draw ``n`` labels uniformly over the three bins, with a jittered concentration.

    Returns ``(labels, concentrations)``. Labels index ``BIN_ORDER``.
    """
    labels = rng.integers(0, len(BIN_ORDER), n)
    anchors = np.array([ANCHORS[analyte][b] for b in BIN_ORDER])
    spread = float(np.diff(anchors).mean()) / 6.0
    return labels, anchors[labels] + spread * rng.standard_normal(n)


def simulate_cohort(analyte: str = "K+", n: int = 128, n_leads: int = 12,
                    noise: float = 0.25, noise_spread: float = 0.0,
                    residual_gain: float = 0.0, residual_window=None,
                    standardize: bool = True, seed: int = 42):
    """Build a synthetic 12-lead cohort from the scaffold.

    Args:
        analyte: Which closure drives morphology.
        n: Number of beats.
        n_leads: Leads per beat. One shared temporal scaffold across all of them.
        noise: Unstructured residual scale, as a multiple of the scaffold's own
            root-mean-square. Absolute noise levels are misleading here: ||t||^2
            is about 0.21 over 256 samples, so a level that looks small against a
            unit signal is an order of magnitude larger than the scaffold.
        noise_spread: Spread of the per-beat noise scale, in natural-log units.
            Zero gives every beat the same noise and therefore nearly the same Pi,
            which makes any Pi-weighted objective indistinguishable from an
            unweighted one. A positive value produces a cohort where the scaffold
            is adequate for some beats and not others, which is the situation
            Pi-reweighting exists to exploit.
        residual_gain: Scale of the structured, concentration-dependent residual.
            Zero leaves the scaffold fully adequate.
        residual_window: Boolean mask the structured residual is confined to.
            Defaults to the whole beat.
        standardize: Rescale the cohort to unit variance, as any real
            preprocessing pipeline does and as Appendix C describes (normalization
            fitted on train only). This is not cosmetic. The scaffold's own
            root-mean-square is about 0.029, while the VP-SDE adds noise of scale
            sigma_t* = 0.707 at the reconstruction time, roughly fifty times
            larger. Without standardization the Tweedie reconstruction is
            essentially pure noise and Pi collapses onto its isotropic null,
            which would make the whole audit read as a scaffold failure when it is
            really a units mistake. Pi itself is scale invariant, so this changes
            no quantity the manuscript reports.
        seed: Seed for the generator.

    Returns:
        ``(x, labels, concentrations)`` with ``x`` shaped ``[n, n_leads, L]``.
    """
    rng = np.random.default_rng(seed)
    labels, concentrations = bin_concentrations(analyte, n, rng)

    clean = np.stack([scaffold_at(analyte, float(c)) for c in concentrations])
    rms = float(np.sqrt((clean ** 2).mean()))

    scales = noise * np.exp(noise_spread * rng.standard_normal(n))
    x = np.repeat(clean[:, None, :], n_leads, axis=1)
    x = x + scales[:, None, None] * rms * rng.standard_normal(x.shape)

    if residual_gain:
        mask = np.ones(L, dtype=bool) if residual_window is None else residual_window
        shape = np.zeros(L)
        shape[mask] = np.sin(np.linspace(0.0, np.pi, int(mask.sum())))
        centred = concentrations - ANALYTES[analyte]["c_ref"]
        x = x + residual_gain * rms * np.einsum("i,j->ij", centred, shape)[:, None, :]

    if standardize:
        x = x / x.std()

    return x.astype(np.float32), labels.astype(np.int64), concentrations
