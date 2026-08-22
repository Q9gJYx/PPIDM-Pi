"""Tangent geometry, local information and projective separation of the scaffold.

Appendix B of the manuscript tabulates, for each analyte at its reference
concentration,

    J(c) = ||t'(c)||^2                 the local information scale
    A(c) = cos^2( t'(c), t(c) )        tangent-value alignment

where the prime is always a derivative with respect to concentration and t(c) is
the *complete integrated* waveform, not an isolated Gaussian lobe. That
distinction is the point of the appendix. Proposition "channel alignment" gives
1, 1/3 and 0 for the amplitude, width and phase channels of a single Gaussian
lobe, and 1, 3/5, 0 for the derivative-of-Gaussian forcing actually used in
eq:mcsharry-z, and neither set carries over to the full waveform, because the
full waveform also contains P, Q, R and S while the derivative touches only T.

This module is also where alignment and identifiability are kept apart.
``alignment`` and ``fisher`` are different functions of different objects: the
first is set by the scaffold, the second by its derivative and the residual
covariance. Proposition "identifiability" constructs families where one is
bounded away from zero while the other vanishes, in both directions.

NumPy and SciPy only, no torch.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .scaffold import (
    A_I,
    ABBR,
    ANALYTES,
    ANCHORS,
    B_I,
    BIN_ORDER,
    HEART_RATE,
    T_IDX,
    THETA,
    WAVES,
    canonical_waveform,
    closure,
    scaffold_at,
    waveform,
)

# Feature-extraction resolution. L = 256 quantises the magnesium width change to
# zero, so morphology features are read off a finer grid than the scaffold itself.
NFEAT = 8192

# Convergence audit: the three centred-difference step sizes per analyte, and the
# tolerances Appendix B reports meeting.
STEPS: dict[str, list] = {
    "K+": [0.10, 0.05, 0.025],
    "Ca2+": [0.20, 0.10, 0.050],
    "Mg2+": [0.05, 0.025, 0.0125],
}
J_REL_SPREAD_TOL = 5e-5
A_ABS_SPREAD_TOL = 2e-7

# Finite-difference step for t'(c) when building the rank-two subspace: the
# finest entry of the convergence audit.
TANGENT_STEP = {"K+": 0.025, "Ca2+": 0.050, "Mg2+": 0.0125}

# Lobe-level squared alignments, proposition "channel alignment" (eq:channel-alignment)
# and the derivative-of-Gaussian forcing the generator actually uses.
LOBE_CONSTANT = {"amplitude": 1.0, "width": 1.0 / 3.0, "phase": 0.0}
DGAUSS_CONSTANT = {"amplitude": 1.0, "width": 3.0 / 5.0, "phase": 0.0}

FEATURE_OF = {"K+": "sharpness", "Ca2+": "qt_ms", "Mg2+": "t_half_width_ms"}
FEATURE_UNIT = {"K+": "(dimensionless ratio) per mEq/L",
                "Ca2+": "ms per mg/dL",
                "Mg2+": "ms per mg/dL"}


def _cos2(x: np.ndarray, y: np.ndarray) -> float:
    """Squared cosine between two vectors, the quantity A and Pi are both built on."""
    denom = float((x @ x) * (y @ y))
    return float((x @ y) ** 2 / denom) if denom > 0 else float("nan")


# --- lobe-level references, validation of the machinery ---------------------

def lobe_reference(n: int = 2_000_001, half_width: float = 40.0,
                   a: float = 0.75, b: float = 0.4) -> dict[str, dict[str, float]]:
    """Numerically check the two lobe-level alignment constants.

    Returns squared cosines of each channel derivative against the lobe itself,
    for a Gaussian lobe (proposition "channel alignment", expecting 1, 1/3, 0)
    and for the derivative-of-Gaussian forcing of eq:mcsharry-z (expecting
    1, 3/5, 0). Both are reported so the gap to the full integrated scaffold,
    where A is 0.0435, 0.0002 and 0.0842, can be read off directly.
    """
    u = np.linspace(-half_width, half_width, n)
    out = {}
    g = a * np.exp(-u ** 2 / (2 * b ** 2))
    out["gaussian"] = {
        "amplitude": _cos2(g / a, g),
        "width": _cos2(g * (u ** 2 / b ** 3), g),
        "phase": _cos2(g * (u / b ** 2), g),
    }
    d = a * u * np.exp(-u ** 2 / (2 * b ** 2))
    out["derivative_of_gaussian"] = {
        "amplitude": _cos2(d / a, d),
        "width": _cos2(d * (u ** 2 / b ** 3), d),
        "phase": _cos2(a * (u ** 2 / b ** 2 - 1) * np.exp(-u ** 2 / (2 * b ** 2)), d),
    }
    return out


# --- tangent, alignment and local information -------------------------------

def tangent(analyte: str, c: float, h: float) -> np.ndarray:
    """t'(c) by centred finite difference in concentration at step h."""
    return (scaffold_at(analyte, c + h) - scaffold_at(analyte, c - h)) / (2.0 * h)


def tangent_geometry(analyte: str, h: float, c: float | None = None) -> dict[str, float]:
    """J(c), A(c) and the two norms, at concentration c and step h.

    Args:
        analyte: One of ``"K+"``, ``"Ca2+"``, ``"Mg2+"``.
        h: Centred finite-difference step, in the analyte's concentration unit.
        c: Concentration. Defaults to the analyte's reference concentration.

    Returns:
        Dict with ``J``, ``A``, ``norm_t`` and ``norm_dt``.
    """
    c0 = ANALYTES[analyte]["c_ref"] if c is None else c
    t0 = scaffold_at(analyte, c0)
    dt = tangent(analyte, c0, h)
    return dict(J=float(dt @ dt), A=_cos2(dt, t0),
                norm_t=float(np.sqrt(t0 @ t0)), norm_dt=float(np.sqrt(dt @ dt)))


def convergence(analyte: str, steps: Sequence[float] | None = None) -> dict[str, object]:
    """The Appendix B convergence audit: J and A across three step sizes.

    Reports the relative spread of J and the absolute spread of A, which the
    manuscript states fall below ``J_REL_SPREAD_TOL`` and ``A_ABS_SPREAD_TOL``.
    """
    hs = list(STEPS[analyte] if steps is None else steps)
    rows = [tangent_geometry(analyte, h) for h in hs]
    js = np.array([r["J"] for r in rows])
    a_s = np.array([r["A"] for r in rows])
    fine = rows[-1]
    return {
        "steps": hs,
        "J_by_step": [float(x) for x in js],
        "A_by_step": [float(x) for x in a_s],
        "J": fine["J"],
        "A": fine["A"],
        "J_rel_spread": float((js.max() - js.min()) / abs(js[-1])),
        "A_abs_spread": float(a_s.max() - a_s.min()),
        "norm_t": fine["norm_t"],
        "norm_dt": fine["norm_dt"],
        "J_normalized": fine["J"] / (fine["norm_t"] ** 2),
    }


def fisher(dt: np.ndarray, sigma: float) -> float:
    """I(c) = ||t'(c)||^2 / sigma^2, manuscript eq:fisher.

    The Cramer-Rao consequence is Var(c_hat) >= sigma^2 / ||t'(c)||^2. Note that
    the isotropic Gaussian model of assumption "gaussian" is a surrogate for
    reasoning about identifiability, not the empirical data model used in the
    experiments.
    """
    return float(dt @ dt) / float(sigma) ** 2


def fisher_anisotropic(dt: np.ndarray, cov: np.ndarray,
                       common_scale: bool = True) -> float:
    """I_Sigma(c) = t'(c)^T Sigma^-1 t'(c), manuscript eq:fisher-anisotropic.

    With ``common_scale`` the result is divided by the isotropic reference
    ``I(c)`` taken at ``sigma_hat^2 = tr(Sigma) / L``, which is the manuscript's
    convention: it makes the ratio dimensionless and equal to 1 when Sigma is
    proportional to the identity, so analytes read on one scale.
    """
    dt = np.asarray(dt, dtype=float)
    cov = np.asarray(cov, dtype=float)
    val = float(dt @ np.linalg.solve(cov, dt))
    if not common_scale:
        return val
    sigma_sq = float(np.trace(cov)) / cov.shape[0]
    return val / (float(dt @ dt) / sigma_sq)


# --- projective separation of the label-specific scaffolds ------------------

def projective_geometry(analyte: str, h: float | None = None) -> dict[str, object]:
    """Separation between the three bin scaffolds, at rank one and rank two.

    Rank one uses the chordal distance of proposition "projective scaffold
    degeneracy",

        rho_P    = |<u1, u2>|,   u_i = t(y_i) / ||t(y_i)||
        d_P      = min_{s=+-1} ||u1 - s u2|| = sqrt(2 (1 - rho_P)),

    which is what eq:degeneracy bounds. Rank two uses the spectral distance
    ||P1 - P2||_2 between the projectors onto span{t(c), t'(c)}, which is what
    eq:projector-bound bounds instead. The two agree to leading order in the
    angle; their ratio is sqrt(2 / (1 + rho_P)) and never exceeds sqrt(2).

    ``rank2_conditioning`` is |R22 / R11| from the QR of [t, t'], that is
    ||t' - proj_t t'|| / ||t||. It is a magnitude ratio, not an angle: it is
    small here only because the tangent is small next to the scaffold.
    Degeneracy of the rank-two span would instead show up as A(c) -> 1, and A is
    0.044, 0.0002 and 0.084, so the two directions are nearly orthogonal.

    One result is exact rather than numerical. z is linear in the lobe
    amplitudes, so for the amplitude channel t(c) = t_rest + (a_T + s_K dc) w_T
    with w_T fixed, hence t'(c) = s_K w_T is independent of c and
    span{t(c), t'(c)} = span{t_rest, w_T} is the *same* subspace at every
    concentration. ``delta_P_rank2`` is therefore identically zero for K+, and
    the integrator returns it to 1e-10. The tangent-augmented potassium scaffold
    carries no label information at all.
    """
    h = TANGENT_STEP[analyte] if h is None else h
    val, proj, cond = {}, {}, {}
    for name in BIN_ORDER:
        c = ANCHORS[analyte][name]
        t0 = scaffold_at(analyte, c)
        dt = tangent(analyte, c, h)
        q, r = np.linalg.qr(np.column_stack([t0, dt]))
        val[name], proj[name] = t0, q @ q.T
        cond[name] = float(abs(r[1, 1] / r[0, 0]))

    rho_p: dict[str, float] = {}
    d_p: dict[str, float] = {}
    rank2: dict[str, float] = {}
    for i, j in ((0, 1), (1, 2), (0, 2)):
        y1, y2 = BIN_ORDER[i], BIN_ORDER[j]
        key = f"{ABBR[y1]},{ABBR[y2]}"
        u1 = val[y1] / np.linalg.norm(val[y1])
        u2 = val[y2] / np.linalg.norm(val[y2])
        rho = float(abs(u1 @ u2))
        rho_p[key] = rho
        d_p[key] = float(np.sqrt(max(0.0, 2.0 * (1.0 - rho))))
        rank2[key] = float(np.linalg.norm(proj[y1] - proj[y2], 2))

    return {
        "anchors": dict(ANCHORS[analyte]),
        "tangent_step": h,
        "rho_P": rho_p,
        "d_P": d_p,
        "projector_distance_rank2": rank2,
        "rank2_conditioning": cond,
        "delta_P_rank2": float(min(rank2.values())),
    }


# --- lobe energy budget -----------------------------------------------------

def lobe_energy_budget() -> dict[str, object]:
    """Share of ||t||^2 carried by each lobe, and the R:T ratio in z, not in a_i.

    Exact for the same reason the T isolation is: z is linear in the amplitudes,
    so subtracting the waveform with a_i = 0 leaves lobe i's contribution alone.
    The forcing coefficients a_i are not waveform amplitudes. a_R / a_T = 40, but
    after integration the peak heights differ by 2.6 and the squared norms by 27.

    The T lobe carrying about 4.3% of the energy is what predicts A ~ 0.043 for
    an amplitude tangent confined to the T contribution, against the 0.044
    measured for the initial analytic closure.
    """
    t = canonical_waveform()
    total = float(t @ t)
    lobes: dict[str, dict[str, float]] = {}
    iso: dict[str, np.ndarray] = {}
    for i, w in enumerate(WAVES):
        a0 = A_I.copy()
        a0[i] = 0.0
        iso[w] = t - waveform(a0, B_I, THETA)
        lobes[w] = {
            "a_i": float(A_I[i]),
            "peak_abs_z": float(np.abs(iso[w]).max()),
            "energy": float(iso[w] @ iso[w]),
            "energy_fraction": float((iso[w] @ iso[w]) / total),
        }
    return {
        "norm_sq": total,
        "lobes": lobes,
        "R_over_T_peak": float(np.abs(iso["R"]).max() / np.abs(iso["T"]).max()),
        "R_over_T_energy": float((iso["R"] @ iso["R"]) / (iso["T"] @ iso["T"])),
    }


# --- morphology features and their scaffold-implied slopes ------------------

def _t_contribution(analyte: str, c: float):
    """The T lobe alone, on the fine grid, with its phase axis and lobe angles."""
    a, b, th = closure(analyte, c)
    a0 = a.copy()
    a0[T_IDX] = 0.0
    full = waveform(a, b, th, n_eval=NFEAT)
    rest = waveform(a0, b, th, n_eval=NFEAT)
    ph = np.mod(np.arange(NFEAT) / NFEAT * 2 * np.pi + np.pi, 2 * np.pi) - np.pi
    return full - rest, ph, th


def _half_width_rad(y: np.ndarray, ph: np.ndarray) -> float:
    """Full width at half maximum, linearly interpolated between samples."""
    peak = float(np.max(y))
    if peak <= 0:
        return float("nan")
    half, i = peak / 2.0, int(np.argmax(y))

    def cross(step):
        j = i
        while 0 <= j + step < len(y) and y[j] > half:
            j += step
        if not (0 <= j < len(y)) or j == i:
            return ph[i]
        y0, y1, p0, p1 = y[j - step], y[j], ph[j - step], ph[j]
        return p0 + (half - y0) * (p1 - p0) / (y1 - y0) if y1 != y0 else p1

    return abs(cross(1) - cross(-1))


def features(analyte: str, c: float, ms_per_rad: float | None = None) -> dict[str, float]:
    """Features of the isolated T lobe: amplitude, sharpness, FWHM and QT.

    Extracting these from the isolated lobe rather than the full waveform avoids
    contaminating a T-wave measurement with the decaying tail of the S wave.
    """
    if ms_per_rad is None:
        ms_per_rad = 60.0 / HEART_RATE * 1000.0 / (2.0 * np.pi)
    y, ph, th = _t_contribution(analyte, c)
    amp = float(np.max(y))
    dy = np.gradient(y, ph)
    sharp = float(np.max(np.abs(dy)) / amp) if amp > 0 else float("nan")
    return dict(
        t_amplitude=amp,
        sharpness=sharp,
        t_half_width_ms=float(_half_width_rad(y, ph) * ms_per_rad),
        qt_ms=float((th[T_IDX] - th[WAVES.index("Q")]) * ms_per_rad),
    )


def feature_slope(analyte: str, h: float) -> float:
    """Scaffold-implied local slope of the analyte's primary morphology feature.

    This is the quantity E1 compares against an observed, confounder-adjusted
    slope in the cohort. The scaffold says what direction and rough magnitude to
    expect; E1 says whether the data agrees.
    """
    ms_per_rad = 60.0 / HEART_RATE * 1000.0 / (2.0 * np.pi)
    c0 = ANALYTES[analyte]["c_ref"]
    key = FEATURE_OF[analyte]
    return (features(analyte, c0 + h, ms_per_rad)[key]
            - features(analyte, c0 - h, ms_per_rad)[key]) / (2.0 * h)


# --- scaffold-direction change under a fixed parameter error ----------------
# Finite, hand-set errors in one T-lobe parameter, not label-induced
# derivatives, so they are computed directly rather than by differencing in
# concentration.
PERTURBATIONS = [
    ("T amplitude a_T +-15%", "a", 0.15),
    ("QT phase theta_T +-10%", "theta", 0.10),
    ("T width b_T +-15%", "b", 0.15),
    ("QT phase theta_T +-20%", "theta", 0.20),
]


def direction_change() -> dict[str, dict[str, float]]:
    """1 - cos^2(t, t_perturbed) for each perturbation, both signs and their mean."""
    t0 = canonical_waveform()
    out: dict[str, dict[str, float]] = {}
    for name, which, frac in PERTURBATIONS:
        signed: dict[str, float] = {}
        for sgn in (+1, -1):
            a, b, th = A_I.copy(), B_I.copy(), THETA.copy()
            if which == "a":
                a[T_IDX] *= 1.0 + sgn * frac
            elif which == "b":
                b[T_IDX] *= 1.0 + sgn * frac
            else:
                th[T_IDX] *= 1.0 + sgn * frac
            signed[f"{sgn:+d}"] = 1.0 - _cos2(t0, waveform(a, b, th))
        signed["mean"] = float(np.mean([signed["+1"], signed["-1"]]))
        out[name] = signed
    return out
