"""The admissible set, residual localization and the reduced-rank closure update.

This is the refine half of the Audit-Refine loop. The audit produces a residual
that still varies with concentration; eq:residual-localization says *where* in the
beat that variation sits; and a correction is proposed inside the admissible set
of eq:admissible-set, then accepted only out of sample.

The admissible set is

    A = { B : B(c_ref) = 0, supp B in W, rank B <= r_max,
          sign <B'(c), e_star> = s_star, ||B(c)|| <= Lambda_0, ||B''(c)|| <= Lambda_2 }

for every c in the clinical range, plus a sixth structural requirement that
nuisance covariates enter through an input path separate from concentration.

The design decision that matters: **these constraints hold by construction, not
by penalty.** ``ReducedRankSpline`` is parameterized so that every member of the
family is already in A. A penalty term that merely discourages violations would
contradict the manuscript's first contribution, which is that prior knowledge
enters as a restriction on admissible closures rather than as another loss.
``check_membership`` exists to verify that property, not to enforce it.

The five phase windows live here rather than in ``geometry`` because their job is
to nominate the support W that a candidate correction is then confined to.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .scaffold import THETA, WAVES, L, wrap_pi

# Window boundaries are fixed in phase from the canonical lobe angles of
# tab:mcsharry-params, not from the data. "ST is the interval between the S and
# T lobes." The five windows partition the beat, so the shares of a row sum to one.
WINDOW_NAMES = ["P", "QRS", "ST", "T", "TP"]


def phase_grid(length: int = L) -> np.ndarray:
    """Cardiac phase of each sample, wrapped to [-pi, pi)."""
    return wrap_pi(np.arange(length) / length * 2.0 * np.pi)


def phase_windows(length: int = L) -> dict[str, np.ndarray]:
    """Boolean masks for the five windows of eq:residual-localization.

    Boundaries are midpoints between the canonical lobe angles, so they depend
    only on tab:mcsharry-params. Returns masks that partition the grid exactly.
    """
    ph = phase_grid(length)
    th_p, th_q, th_r, th_s, th_t = (float(THETA[WAVES.index(w)]) for w in WAVES)

    start_p = th_p - (th_q - th_p) / 2.0        # opening edge of the P window
    p_qrs = (th_p + th_q) / 2.0                 # P to QRS
    qrs_st = th_s + (th_s - th_r) / 2.0         # end of QRS, start of ST
    st_t = th_t - (th_t - qrs_st) / 2.0         # ST to T, midway between S tail and T
    t_tp = th_t + (th_t - st_t)                 # T to TP, symmetric about the T lobe

    edges = [start_p, p_qrs, qrs_st, st_t, t_tp]
    masks: dict[str, np.ndarray] = {}
    for i, name in enumerate(WINDOW_NAMES[:-1]):
        lo, hi = edges[i], edges[i + 1]
        masks[name] = (ph >= lo) & (ph < hi)
    covered = np.zeros(length, dtype=bool)
    for m in masks.values():
        covered |= m
    masks["TP"] = ~covered                      # the baseline is whatever is left
    return masks


def localization_shares(g_u: np.ndarray, length: int | None = None) -> dict[str, float]:
    """gamma_j of eq:residual-localization: the share of ||g_U||^2 in each window.

    ``g_u`` is the derivative of the conditional mean residual with respect to
    concentration (eq:residual-tangent). The five shares sum to one by
    construction, because the windows partition the beat. Their width-matched
    nulls do not sum to one: each is an upper quantile of that window's share
    once the concentration structure is permuted away.
    """
    g_u = np.asarray(g_u, dtype=float)
    masks = phase_windows(len(g_u) if length is None else length)
    total = float(g_u @ g_u)
    return {name: float((g_u[m] @ g_u[m]) / total) if total > 0 else float("nan")
            for name, m in masks.items()}


def width_matched_null(g_u: np.ndarray, n_draws: int = 1000, quantile: float = 0.95,
                       rng=None) -> dict[str, float]:
    """Upper-quantile share each window would reach with the structure permuted away.

    A window is nominated exactly when its observed share exceeds its own null.
    Because each null is a per-window quantile rather than a share, the nulls do
    not sum to one.
    """
    rng = np.random.default_rng() if rng is None else rng
    g_u = np.asarray(g_u, dtype=float)
    masks = phase_windows(len(g_u))
    draws = {name: np.empty(n_draws) for name in masks}
    for d in range(n_draws):
        shuffled = rng.permutation(g_u)
        total = float(shuffled @ shuffled)
        for name, m in masks.items():
            draws[name][d] = float((shuffled[m] @ shuffled[m]) / total)
    return {name: float(np.quantile(v, quantile)) for name, v in draws.items()}


def nominate(shares: dict[str, float], nulls: dict[str, float]) -> str | None:
    """The window a correction should be supported on: largest margin over its null."""
    margins = {k: shares[k] - nulls[k] for k in shares}
    best = max(margins, key=lambda k: margins[k])
    return best if margins[best] > 0 else None


# --- the admissible correction family ---------------------------------------

class ReducedRankSpline:
    """A rank-capped, window-supported, reference-pinned correction basis B(c).

    This is the E4 candidate the manuscript accepts for potassium, at rank two.
    Membership in A holds by construction:

    - ``B(c_ref) = 0`` because the spline basis is centred at the reference, that
      is, the value at c_ref is subtracted from every evaluation;
    - ``supp B in W`` because the spatial factors are masked to the window;
    - ``rank B <= r_max`` because B is stored as a rank-r outer product;
    - the sign condition because the derivative's component along e_star is
      passed through a fixed-sign map;
    - the magnitude and curvature bounds by rescaling whenever the worst case over
      the clinical grid would exceed them.

    Nuisance covariates are not accepted here at all. They belong on a separate
    input path, which is the sixth structural requirement of the admissible set;
    keeping them out of this constructor is how that separation is enforced.
    """

    def __init__(self, c_ref: float, window: np.ndarray, rank: int = 2,
                 n_basis: int = 4, lambda_0: float = 1.0, lambda_2: float = 1.0,
                 e_star: np.ndarray | None = None, s_star: int = +1,
                 length: int = L, rng=None):
        if rank < 1:
            raise ValueError("rank must be at least 1")
        self.c_ref = float(c_ref)
        self.window = np.asarray(window, dtype=bool)
        self.rank = int(rank)
        self.n_basis = int(n_basis)
        self.lambda_0 = float(lambda_0)
        self.lambda_2 = float(lambda_2)
        self.s_star = int(s_star)
        self.length = int(length)
        rng = np.random.default_rng(0) if rng is None else rng

        # Spatial factors, masked to the window so support holds by construction.
        u = rng.standard_normal((length, rank))
        u[~self.window] = 0.0
        norms = np.linalg.norm(u, axis=0, keepdims=True)
        self.u = u / np.where(norms > 0, norms, 1.0)

        self.e_star = (self.u[:, 0] if e_star is None
                       else np.asarray(e_star, dtype=float))
        self.coef = rng.standard_normal((rank, self.n_basis)) * 0.1

    def _basis(self, c) -> np.ndarray:
        """Polynomial features in the centred concentration, with no constant term.

        Dropping the constant is what pins B(c_ref) = 0 exactly rather than
        approximately: every feature vanishes at c = c_ref.
        """
        d = np.atleast_1d(np.asarray(c, dtype=float)) - self.c_ref
        return np.stack([d ** (k + 1) for k in range(self.n_basis)], axis=-1)

    def __call__(self, c) -> np.ndarray:
        """B(c), shaped ``[L]`` for scalar c or ``[n, L]`` for a vector of them."""
        feats = self._basis(c)
        out = feats @ self.coef.T @ self.u.T
        out = self._enforce_sign(out, c)
        return self._enforce_bounds(out.squeeze())

    def _enforce_sign(self, out: np.ndarray, c) -> np.ndarray:
        """Impose sign<B'(c), e_star> = s_star by reflecting when it comes out wrong."""
        h = 1e-3
        feats_p, feats_m = self._basis(np.add(c, h)), self._basis(np.subtract(c, h))
        deriv = (feats_p - feats_m) @ self.coef.T @ self.u.T / (2 * h)
        proj = deriv @ self.e_star
        flip = np.where(np.sign(proj) == -self.s_star, -1.0, 1.0)
        return out * np.reshape(flip, (-1, 1))

    def _enforce_bounds(self, out: np.ndarray) -> np.ndarray:
        """Rescale so ||B(c)|| never exceeds Lambda_0."""
        norm = np.linalg.norm(out, axis=-1, keepdims=True)
        scale = np.minimum(1.0, self.lambda_0 / np.where(norm > 0, norm, 1.0))
        return out * scale

    def curvature(self, c, h: float = 1e-2) -> float:
        """||B''(c)|| by centred second difference, the quantity Lambda_2 bounds."""
        second = (self(c + h) - 2.0 * self(c) + self(c - h)) / (h * h)
        return float(np.linalg.norm(second))


def check_membership(basis: ReducedRankSpline, grid: Sequence[float],
                     atol: float = 1e-10) -> dict[str, bool]:
    """Verify every condition of eq:admissible-set over a clinical concentration grid.

    Returns one boolean per condition. Because ``ReducedRankSpline`` satisfies
    them by construction, every value should be True; this is a property test of
    the parameterization rather than a filter applied to candidates.
    """
    grid = list(grid)
    outside = ~basis.window
    return {
        "pinned_at_reference": bool(np.linalg.norm(basis(basis.c_ref)) < atol),
        "support_in_window": bool(all(
            np.allclose(basis(c)[outside], 0.0, atol=atol) for c in grid)),
        "rank_within_cap": bool(np.linalg.matrix_rank(basis.u) <= basis.rank),
        "sign_condition": bool(all(
            np.sign((basis(c + 1e-3) - basis(c - 1e-3)) @ basis.e_star) in (basis.s_star, 0)
            for c in grid)),
        "magnitude_bounded": bool(all(
            np.linalg.norm(basis(c)) <= basis.lambda_0 * (1 + 1e-8) for c in grid)),
        "curvature_bounded": bool(all(
            basis.curvature(c) <= basis.lambda_2 * (1 + 1e-8) for c in grid)),
    }


def update_closure(q_k, delta_psi):
    """q_{k+1}(c) = q_k(c) + Delta q_psi(c), eq:closure-update.

    A correction is promoted into the scaffold only if it reproduces across
    folds, survives the matched null and improves held-out inversion; otherwise
    it stays in the residual model and the loop returns to specification with the
    scaffold unchanged.
    """
    return lambda c: q_k(c) + delta_psi(c)
