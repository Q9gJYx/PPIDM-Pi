"""The executable forward scaffold: closure followed by a fixed waveform generator.

The manuscript writes the scaffold as

    c --q_phi--> {a_i(c), b_i(c), theta_i(c)}_{i in P,Q,R,S,T} --G_M(.;omega_0)--> t_phi(c)

(eq:implemented-scaffold). This module implements both halves and nothing else.
``closure`` is the concentration-to-morphology map q_phi of eq:closure-rules;
``waveform`` is the fixed McSharry generator G_M of eq:mcsharry. Only the second
is physics: the generator is never refit by any experiment, while the closure is
prespecified at initialization and audited by E1.

Deliberately not here: any membrane state, action-potential-duration surrogate or
Nernst quantity. Section 2.1 of the manuscript is explicit that none of these is
passed to G_M, and that the closure slopes were not derived from the Nernst
relation. Prior electrophysiology constrains which closures are admissible (see
``ppidm_pi.admissible``); it does not compute one.

NumPy and SciPy only, no torch. The scaffold is evaluated once per concentration
and cached, and keeping it torch-free lets ``scripts/scaffold_geometry.py``
reproduce the manuscript's Appendix B numbers without a deep-learning install.
"""

from __future__ import annotations

import numpy as np
from scipy.integrate import solve_ivp

# --- McSharry et al. (2003), Table 1; manuscript tab:mcsharry-params ---------
WAVES: list[str] = ["P", "Q", "R", "S", "T"]
THETA = np.array([-np.pi / 3, -np.pi / 12, 0.0, np.pi / 12, np.pi / 2])
A_I = np.array([1.2, -5.0, 30.0, -7.5, 0.75])
B_I = np.array([0.25, 0.1, 0.1, 0.1, 0.4])
T_IDX = WAVES.index("T")

L = 256            # samples per phase-resampled beat, as in the manuscript
HEART_RATE = 60.0  # bpm, the rate at which the canonical parameters are specified

# --- the closure, manuscript eq:closure-rules -------------------------------
# Additive rules. Each modulated parameter equals its canonical reference value
# plus s * (c - c_ref). One channel per analyte, and only the T lobe moves.
#
# Provenance, quoted from the manuscript: s_K = 0.75(0.15) = 0.1125,
# s_Ca = -0.02 and s_Mg = 0.40(0.05) = 0.020. "Neither those earlier relative
# coefficients nor these s values were estimated from the MIMIC cohort or
# derived from the Nernst relation."
ANALYTES: dict[str, dict] = {
    "K+": dict(s=0.1125, c_ref=4.25, channel="amplitude", unit="mEq/L"),
    "Ca2+": dict(s=-0.020, c_ref=9.50, channel="phase", unit="mg/dL"),
    "Mg2+": dict(s=0.020, c_ref=1.95, channel="width", unit="mg/dL"),
}

# --- clinical bin anchors, manuscript "Experimental Setup" -------------------
# One fixed concentration per bin. Only the normal anchor is the midpoint of a
# bounded interval; the hypo and hyper bins are open ended, so their anchors are
# prespecified modelling representatives. The normal anchor coincides with c_ref
# by construction, so the normal bin maps to the canonical waveform.
ANCHORS: dict[str, dict[str, float]] = {
    "K+": {"Hypo": 3.00, "Normal": 4.25, "Hyper": 5.50},
    "Ca2+": {"Hypo": 7.50, "Normal": 9.50, "Hyper": 11.50},
    "Mg2+": {"Hypo": 1.40, "Normal": 1.95, "Hyper": 2.50},
}
BIN_ORDER: list[str] = ["Hypo", "Normal", "Hyper"]
ABBR = {"Hypo": "H", "Normal": "N", "Hyper": "Hy"}


def wrap_pi(x):
    """Wrap an angle to [-pi, pi), the convention used throughout the manuscript."""
    return np.mod(x + np.pi, 2.0 * np.pi) - np.pi


def angular_frequency(heart_rate: float = HEART_RATE) -> float:
    """omega = 2 pi HR / 60, manuscript eq:omega-hr.

    The scaffold fixes HR at 60 bpm, so omega_0 = 2 pi rad/s. It does not make
    omega electrolyte dependent and does not use a beat-specific omega_m. This
    is a single-beat morphology model, not an HRV model.
    """
    return 2.0 * np.pi * heart_rate / 60.0


def closure(analyte: str, c: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """q_phi(c): the concentration-to-morphology map of eq:closure-rules.

    Returns ``(a, b, theta)`` with the analyte's single channel modulated at
    concentration ``c`` and every other parameter at its canonical value, so
    q_phi(c_ref) recovers the canonical morphology exactly (eq:closure-family).

    Args:
        analyte: One of ``"K+"``, ``"Ca2+"``, ``"Mg2+"``.
        c: Paired serum laboratory concentration, in that analyte's unit
            (mEq/L for potassium, mg/dL for calcium and magnesium).

    Returns:
        Three length-5 arrays, ordered as ``WAVES``.
    """
    if analyte not in ANALYTES:
        raise ValueError(f"Unknown analyte {analyte!r}. Available: {list(ANALYTES)}")
    spec = ANALYTES[analyte]
    a, b, th = A_I.copy(), B_I.copy(), THETA.copy()
    d = c - spec["c_ref"]
    if spec["channel"] == "amplitude":          # eq:k-rule
        a[T_IDX] = a[T_IDX] + spec["s"] * d
    elif spec["channel"] == "width":            # eq:mg-rule
        b[T_IDX] = b[T_IDX] + spec["s"] * d
    else:                                       # eq:ca-rule, phase channel
        # QT varies inversely with [Ca2+]: theta_T - theta_Q shrinks as c rises.
        # The wrap is what eq:ca-rule writes; it is inert at clinical range
        # because the generator wraps the phase difference again anyway.
        th[T_IDX] = wrap_pi(th[T_IDX] + spec["s"] * d)
    return a, b, th


def waveform(a, b, theta, n_eval: int = L, heart_rate: float = HEART_RATE,
             rtol: float = 1e-10, atol: float = 1e-12) -> np.ndarray:
    """G_M(.; omega): integrate one cardiac cycle and return z, manuscript eq:mcsharry.

    Solves the limit-cycle system

        du/dt = rho u - omega v,  dv/dt = rho v + omega u,  rho = 1 - sqrt(u^2 + v^2)
        dz/dt = -sum_i a_i dtheta_i exp(-dtheta_i^2 / (2 b_i^2)) - z

    from ``(u, v, z) = (1, 0, 0)`` over one period, with ``dtheta_i`` wrapped to
    ``[-pi, pi)``, sampling z at ``n_eval`` points.

    The integrator settings are the manuscript's own: LSODA at rtol 1e-10 and
    atol 1e-12 with ``max_step = period / 2000``, and an endpoint-exclusive grid.
    They are tight because Appendix B reports J to a relative spread below 5e-5
    and A to an absolute spread below 2e-7 across finite-difference step sizes,
    and a looser tolerance does not resolve that.

    Args:
        a, b, theta: Length-5 lobe parameters, ordered as ``WAVES``.
        n_eval: Samples per beat. ``L`` (256) for the scaffold itself; feature
            extraction uses a finer grid, see ``ppidm_pi.geometry.NFEAT``.
        heart_rate: Beats per minute. Fixed at 60 for the scaffold.
        rtol, atol: Passed to ``solve_ivp``.

    Returns:
        Array of shape ``(n_eval,)``, the sampled z coordinate. Note that z is a
        phenomenological lead voltage, not a membrane potential.
    """
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    th = np.asarray(theta, dtype=float)
    w = angular_frequency(heart_rate)
    period = 2.0 * np.pi / w

    def rhs(t, y):
        u, v, z = y
        rho = 1.0 - np.hypot(u, v)
        phase = np.arctan2(v, u)
        dth = np.mod(phase - th + np.pi, 2.0 * np.pi) - np.pi
        dz = -np.sum(a * dth * np.exp(-(dth ** 2) / (2.0 * b ** 2))) - z
        return [rho * u - w * v, rho * v + w * u, dz]

    ts = np.linspace(0.0, period, n_eval, endpoint=False)
    sol = solve_ivp(rhs, (0.0, period), [1.0, 0.0, 0.0], t_eval=ts,
                    rtol=rtol, atol=atol, method="LSODA", max_step=period / 2000)
    if not sol.success:
        raise RuntimeError(f"integration failed: {sol.message}")
    return sol.y[2]


def scaffold_at(analyte: str, c: float, n_eval: int = L) -> np.ndarray:
    """t_phi(c) = G_M(q_phi(c); omega_0), the whole of eq:implemented-scaffold."""
    return waveform(*closure(analyte, c), n_eval=n_eval)


def canonical_waveform(n_eval: int = L) -> np.ndarray:
    """The canonical morphology, which every closure recovers at its reference."""
    return waveform(A_I, B_I, THETA, n_eval=n_eval)


def lobe_contribution(analyte: str, c: float, wave: str = "T",
                      n_eval: int = L) -> np.ndarray:
    """Isolate one lobe's contribution to z, exactly.

    z is linear in the lobe amplitudes a_i, so subtracting the waveform generated
    with ``a_wave = 0`` removes every other lobe without approximation. Appendix B
    relies on this twice: to measure T-wave features without contamination from
    the decaying S tail, and to compute the lobe energy budget.
    """
    idx = WAVES.index(wave)
    a, b, th = closure(analyte, c)
    a0 = a.copy()
    a0[idx] = 0.0
    return waveform(a, b, th, n_eval=n_eval) - waveform(a0, b, th, n_eval=n_eval)


def bin_scaffolds(analyte: str, n_eval: int = L) -> dict[str, np.ndarray]:
    """t(y) at each of the three bin anchors, keyed by bin name."""
    return {name: scaffold_at(analyte, ANCHORS[analyte][name], n_eval=n_eval)
            for name in BIN_ORDER}
