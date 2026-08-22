"""The Plausibility Index Pi, and the nulls that make it readable.

Pi measures how much of a signal's energy lies in the subspace a specified
scaffold can represent. The manuscript's decomposition (eq:decomposition) splits
an observation into the part the scaffold represents and the part it does not,

    x = K(x; y) + U(x; y),      U(x; y) = x - K(x; y),

and eq:pi-def scores the split by energy share. At rank one this is exactly a
squared cosine (proposition "cosine", eq:pi-cosine), which is why Pi inherits
scale invariance in both arguments and the two extreme cases.

The single most important thing in this module is that **raw Pi is never the
comparison**. Proposition "projector distance and rank effect" (eq:rank-null)
gives E[Pi_S] = r / L for a direction uniform on the sphere, so a larger
subspace scores higher for free. Everything reported in the manuscript is a null
excess: Pi minus the expectation of a rank- and covariance-matched null. Use
``null_excess`` or ``empirical_null_excess``, not ``plausibility_index``, when
comparing scaffolds of different size.

Torch, because these run inside the training loop. The scaffold that feeds them
comes from ``ppidm_pi.scaffold`` as NumPy and is converted once.

Shape convention. A multi-lead observation is ``[..., C, L]``: eq:projection-leadwise
projects each lead onto the one shared temporal scaffold t(y), giving a per-lead
index, and the manuscript reports the mean over leads as the sample-level Pi.
The physics loss instead sums over leads. Getting this asymmetry right is what
makes the reweighted objective broadcast correctly against a per-sample weight.
"""

from __future__ import annotations

import numpy as np
import torch

EPS = 1e-12


def as_scaffold(t, device=None, dtype=torch.float32) -> torch.Tensor:
    """Convert a NumPy scaffold from ``ppidm_pi.scaffold`` into a torch tensor."""
    if isinstance(t, torch.Tensor):
        return t.to(device=device, dtype=dtype) if device is not None else t.to(dtype)
    return torch.as_tensor(np.asarray(t), dtype=dtype, device=device)


# --- rank-one decomposition, eq:decomposition and eq:projection -------------

def project(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """K(x; y), the orthogonal projection onto span{t(y)}.

    Applied along the last axis, so a ``[..., C, L]`` observation is projected
    lead by lead onto the one shared temporal scaffold, which is exactly
    eq:projection-leadwise. The natural generalization to a lead-specific
    scaffold lambda (x) t(y) is named in the manuscript but not used.

    Args:
        x: Observation, ``[..., L]``.
        t: Scaffold waveform. ``[L]`` for one shared scaffold, or any shape that
            broadcasts against ``x``, such as ``[B, 1, L]`` when each sample in a
            batch carries its own label's scaffold.

    Returns:
        Tensor of the same shape as ``x``.
    """
    # Clamped rather than offset, so the projection of a well-scaled signal is
    # exact. See projective_distance for why the difference is not cosmetic.
    denom = torch.clamp((t * t).sum(dim=-1, keepdim=True), min=EPS)
    return (x * t).sum(dim=-1, keepdim=True) / denom * t


def residual(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """U(x; y) = x - K(x; y), the part the scaffold does not represent."""
    return x - project(x, t)


def plausibility_per_lead(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Pi for each lead separately, eq:pi-def applied along the last axis.

    Returns a tensor of shape ``x.shape[:-1]``.
    """
    k = project(x, t)
    u = x - k
    k_sq = (k * k).sum(dim=-1)
    u_sq = (u * u).sum(dim=-1)
    return k_sq / (k_sq + u_sq + EPS)


def plausibility_index(x: torch.Tensor, t: torch.Tensor,
                       leads: bool = True) -> torch.Tensor:
    """The sample-level Pi of eq:pi-def, meaned over leads.

    Args:
        x: Observation. ``[..., C, L]`` when ``leads``, else ``[..., L]``.
        t: Scaffold waveform ``[L]``.
        leads: Whether the second-to-last axis is a lead axis to average over.
            The manuscript reports the mean over leads as the sample-level index.

    Returns:
        ``[...]``, one scalar per sample. This per-sample shape is what the
        reweighted objective of eq:ppidm-pi-loss multiplies against.
    """
    per_lead = plausibility_per_lead(x, t)
    if leads and per_lead.dim() >= 1:
        return per_lead.mean(dim=-1)
    return per_lead


def cos2(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """cos^2(x, t(y)), which proposition "cosine" says equals Pi at rank one.

    Kept as a separate function so the identity of eq:pi-cosine can be checked
    rather than assumed. ``plausibility_per_lead`` computes the energy-share
    form; this computes the cosine form; they agree to machine precision.
    """
    num = (x * t).sum(dim=-1) ** 2
    den = (x * x).sum(dim=-1) * (t * t).sum(dim=-1) + EPS
    return num / den


# --- finite-rank extension, eq:pi-subspace ---------------------------------

def subspace_projector(basis: torch.Tensor) -> torch.Tensor:
    """Orthogonal projector P onto the column span of ``basis`` (``[L, r]``)."""
    q, _ = torch.linalg.qr(basis)
    return q @ q.T


def plausibility_subspace(x: torch.Tensor, projector: torch.Tensor) -> torch.Tensor:
    """Pi_{S_y}(x) = ||P_y x||^2 / ||x||^2, eq:pi-subspace.

    The label is encoded by the subspace, so no second argument is needed.

    Do not compare this across ranks without a matched null: eq:rank-null makes
    the expectation r / L under an isotropic direction, so rank alone moves it.
    """
    px = x @ projector.T
    return (px * px).sum(dim=-1) / ((x * x).sum(dim=-1) + EPS)


def plausibility_whitened(x: torch.Tensor, t: torch.Tensor,
                          cov: torch.Tensor) -> torch.Tensor:
    """Pi_Sigma, the covariance-weighted index of eq:pi-whitened.

    Inner products are taken in the Sigma^-1 metric. Under Sigma proportional to
    the identity this reduces to the isotropic Pi.
    """
    sol_t = torch.linalg.solve(cov, t)  # noqa: E501
    num = (x * sol_t).sum(dim=-1) ** 2
    den = (x * torch.linalg.solve(cov, x.unsqueeze(-1)).squeeze(-1)).sum(dim=-1) \
        * (t * sol_t).sum() + EPS
    return num / den


# --- nulls: what Pi has to beat --------------------------------------------

def isotropic_null(rank: int, length: int) -> float:
    """E[Pi_S] = r / L for a direction uniform on the sphere, eq:rank-null.

    At the manuscript's L = 256 a rank-one scaffold sits at about 0.004. This is
    the number a scaffold has to beat before any of its alignment counts.
    """
    return rank / length


def null_excess(pi, rank: int, length: int):
    """Pi minus its isotropic rank-matched null.

    A scaffold aligning no better than an arbitrary subspace of the same
    dimension scores zero, which is the property that makes null excess
    comparable across ranks where raw Pi is not.
    """
    return pi - isotropic_null(rank, length)


def empirical_null_excess(x: torch.Tensor, t: torch.Tensor, cov: torch.Tensor,
                          n_draws: int = 256, generator=None,
                          leads: bool = True) -> torch.Tensor:
    """Pi minus a rank- and covariance-matched empirical null.

    Follows the manuscript's recipe: whiten with the fitted training covariance,
    apply random orthogonal rotations in whitened coordinates, map back, and take
    the mean Pi of the rotated scaffolds as the null. Rotating the scaffold
    rather than the data keeps the rank fixed at one while destroying any
    alignment specific to this scaffold.

    Args:
        x: Observations, ``[..., C, L]`` when ``leads``.
        t: Scaffold waveform ``[L]``.
        cov: Fitted training residual covariance ``[L, L]``.
        n_draws: Number of random rotations averaging into the null.
        generator: Optional ``torch.Generator`` for reproducibility.
        leads: Passed through to ``plausibility_index``.

    Returns:
        Same shape as ``plausibility_index(x, t, leads)``.
    """
    length = t.shape[-1]
    chol = torch.linalg.cholesky(cov)
    t_white = torch.linalg.solve_triangular(chol, t.reshape(-1, 1), upper=False)

    observed = plausibility_index(x, t, leads=leads)
    acc = torch.zeros_like(observed)
    for _ in range(n_draws):
        gauss = torch.randn(length, length, dtype=t.dtype, device=t.device,
                            generator=generator)
        rot, _ = torch.linalg.qr(gauss)
        t_rot = (chol @ (rot @ t_white)).reshape(-1)
        acc = acc + plausibility_index(x, t_rot, leads=leads)
    return observed - acc / n_draws


# --- projective separation, eq:degeneracy ----------------------------------

def projective_distance(t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
    """d_P = sqrt(2 (1 - |<u1, u2>|)), the chordal distance of eq:degeneracy.

    Bounds how far apart two labels' Pi values can be:
    |sqrt(Pi(x, y1)) - sqrt(Pi(x, y2))| <= d_P. Corollary "uninformative" is the
    limiting case: if every t(y) spans the same line then d_P = 0 and Pi carries
    no label information at all, however well it aligns.
    """
    # Clamp the norm rather than adding EPS to it. An additive guard perturbs the
    # normalization by EPS/||t||, which differs between two scaffolds of different
    # scale, and d_P takes a square root of (1 - rho), so a relative perturbation
    # of 1e-12 surfaces at 1e-6. Clamping guards the degenerate case and leaves
    # every non-degenerate one exact.
    u1 = t1 / torch.clamp(t1.norm(), min=EPS)
    u2 = t2 / torch.clamp(t2.norm(), min=EPS)
    rho = (u1 * u2).sum().abs()
    return torch.sqrt(torch.clamp(2.0 * (1.0 - rho), min=0.0))


# --- multi-beat aggregation, eq:multibeat ----------------------------------

def multibeat_plausibility(beats: torch.Tensor, t: torch.Tensor,
                           leads: bool = True) -> dict:
    """Order-free aggregation of Pi over M beats, proposition "multibeat".

    Returns every quantity of eq:multibeat so the two identities

        Pi^(M) = sum_m w_m Pi(x_m) = Pi_bar + M Cov(w, Pi)
        Pi^(M) = (Pi^(1) + kappa phi(u)) / (1 + kappa)

    can be checked against each other. All three forms are permutation-invariant
    in beat index, which is corollary "variability blind": a static rank-one
    scaffold cannot tell alternans from a permuted sequence.

    Args:
        beats: ``[M, C, L]`` when ``leads``, else ``[M, L]``.
        t: Scaffold waveform ``[L]``.

    Returns:
        Dict with ``pi_M``, ``pi_bar``, ``weights``, ``pi_per_beat``, ``kappa``,
        ``phi`` and ``pi_mean_beat``.
    """
    m = beats.shape[0]
    flat = beats.reshape(m, -1)
    energies = (flat * flat).sum(dim=-1)
    weights = energies / (energies.sum() + EPS)

    pi_per_beat = plausibility_index(beats, t, leads=leads)
    pi_bar = pi_per_beat.mean()
    pi_m = (weights * pi_per_beat).sum()

    mean_beat = beats.mean(dim=0)
    pi_one = plausibility_index(mean_beat, t, leads=leads)
    deltas = beats - mean_beat
    variability = (deltas * deltas).sum()
    kappa = variability / (m * (mean_beat * mean_beat).sum() + EPS)

    dev = deltas.reshape(m, -1)
    u = (mean_beat / (mean_beat.norm() + EPS)).reshape(-1)
    phi = ((dev @ u) ** 2).sum() / (variability + EPS)

    return {
        "pi_M": pi_m,
        "pi_bar": pi_bar,
        "weights": weights,
        "pi_per_beat": pi_per_beat,
        "kappa": kappa,
        "phi": phi,
        "pi_mean_beat": pi_one,
    }
