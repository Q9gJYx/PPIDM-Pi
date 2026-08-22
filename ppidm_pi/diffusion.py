"""VP-SDE diffusion, the PPIDM objectives and the two-stage Pi-reweighting bridge.

Appendix A of the manuscript fixes the generative model: a variance-preserving
SDE (eq:forward-sde) trained by denoising score matching (eq:score-loss) with
weighting lambda(t) = sigma_t^2, and a one-step Tweedie denoiser (eq:tweedie) for
reconstruction. Configuration is tab:diffusion-config and is reproduced in
``DEFAULTS`` below.

Two things here are easy to get wrong and matter.

First, ``t_star`` is *defined*, not tuned. Eq:tstar sets the reconstruction time
by alpha_t = sigma_t = 1/sqrt(2), unit signal-to-noise ratio, which is a property
of the schedule rather than a constant anyone chose. It is solved in closed form.

Second, PPIDM-Pi is a **one-step reweighting heuristic**, not a fixed-point
objective. Stage 1 fits standard PPIDM. The weights Pi_tilde are then computed
once from the frozen Stage-1 model at t_star and cached. Stage 2 fine-tunes the
score network with those weights held fixed; they are never iterated. At
deployment Pi is recomputed from a *Stage-2* reconstruction, so a cached training
weight is never reused as an inference score. ``cache_pi_weights`` is that bridge
and it runs under ``torch.no_grad``.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any

import torch

from .plausibility import plausibility_index, project

# tab:diffusion-config
DEFAULTS: dict[str, Any] = {
    "beta_min": 0.1,
    "beta_max": 20.0,
    "t_eps": 1e-5,          # training times are drawn from U(t_eps, 1)
    "n_reverse_steps": 1000,
    "alpha_phys": 0.1,      # Stage-1 physics weight
    "beta_pi": 0.5,         # Stage-2 exponent, validation selected
    "seeds": (42, 123, 456, 789, 1011),
}


class VPSDE:
    """The variance-preserving SDE of eq:forward-sde, with a linear beta schedule.

        dx = -0.5 beta(t) x dt + sqrt(beta(t)) dw,    beta(t) = beta_min + t (beta_max - beta_min)

    The perturbation kernel is Gaussian with mean alpha_t x_0 and standard
    deviation sigma_t, where alpha_t = exp(-0.5 int_0^t beta) and
    sigma_t = sqrt(1 - alpha_t^2).

    Note this is a linear-beta VP schedule, not a cosine schedule. The two put
    t_star in different places, so the choice is not cosmetic.
    """

    def __init__(self, beta_min: float = 0.1, beta_max: float = 20.0,
                 t_eps: float = 1e-5):
        self.beta_min = float(beta_min)
        self.beta_max = float(beta_max)
        self.t_eps = float(t_eps)

    def beta(self, t):
        """beta(t), the noise schedule."""
        return self.beta_min + t * (self.beta_max - self.beta_min)

    def _log_mean_coeff(self, t):
        """-0.5 int_0^t beta(s) ds."""
        return -0.25 * t ** 2 * (self.beta_max - self.beta_min) - 0.5 * t * self.beta_min

    def alpha(self, t):
        """alpha_t, the signal coefficient of the perturbation kernel."""
        return torch.exp(self._log_mean_coeff(t)) if torch.is_tensor(t) \
            else math.exp(self._log_mean_coeff(t))

    def sigma(self, t):
        """sigma_t, the noise scale of the perturbation kernel."""
        a = self.alpha(t)
        return torch.sqrt(1.0 - a ** 2) if torch.is_tensor(t) else math.sqrt(1.0 - a ** 2)

    def t_star(self) -> float:
        """The unit-SNR reconstruction time of eq:tstar, in closed form.

        alpha_t = sigma_t = 1/sqrt(2) requires alpha_t^2 = 1/2, that is
        int_0^t beta(s) ds = ln 2, a quadratic in t:

            0.5 (beta_max - beta_min) t^2 + beta_min t - ln 2 = 0.

        With the manuscript's schedule this gives t_star = 0.258960...  It is a
        property of the schedule, not a tuned constant.
        """
        a = 0.5 * (self.beta_max - self.beta_min)
        b = self.beta_min
        c = -math.log(2.0)
        return (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)

    def marginal(self, x0: torch.Tensor, t: torch.Tensor, noise=None):
        """Sample x_t from the perturbation kernel; return ``(x_t, noise, sigma_t)``."""
        if noise is None:
            noise = torch.randn_like(x0)
        shape = (-1,) + (1,) * (x0.dim() - 1)
        a = self.alpha(t).reshape(shape)
        s = self.sigma(t).reshape(shape)
        return a * x0 + s * noise, noise, s

    def sample_t(self, n: int, device=None, generator=None) -> torch.Tensor:
        """Draw training times from U(t_eps, 1), as tab:diffusion-config specifies."""
        u = torch.rand(n, device=device, generator=generator)
        return self.t_eps + (1.0 - self.t_eps) * u


# --- losses -----------------------------------------------------------------

def score_matching_loss(score: torch.Tensor, noise: torch.Tensor,
                        sigma: torch.Tensor, per_sample: bool = False) -> torch.Tensor:
    """L_score of eq:score-loss with lambda(t) = sigma_t^2.

    The conditional score is -noise / sigma_t, so the weighted residual
    sigma_t * s_theta + noise is what gets squared. Writing it this way keeps the
    loss finite as sigma_t goes to zero.

    Args:
        score: Network output s_theta(x_t, t, y), same shape as ``noise``.
        noise: The noise actually added by ``VPSDE.marginal``.
        sigma: sigma_t, broadcastable against ``noise``.
        per_sample: Return one scalar per sample rather than a batch mean. The
            reweighted objective of eq:ppidm-pi-loss needs the per-sample form.
    """
    resid = (score * sigma + noise) ** 2
    flat = resid.reshape(resid.shape[0], -1).mean(dim=-1)
    return flat if per_sample else flat.mean()


def tweedie_denoise(x_t: torch.Tensor, score: torch.Tensor,
                    alpha: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
    """x_hat_0 = (x_t + sigma_t^2 s_theta) / alpha_t, the one-step denoiser of eq:tweedie."""
    return (x_t + sigma ** 2 * score) / alpha


def physics_loss(x0_hat: torch.Tensor, x0: torch.Tensor, t: torch.Tensor,
                 per_sample: bool = False) -> torch.Tensor:
    """L_phys of eq:phys-loss: squared error between the two projections.

    The weighting w(t) is constant, per tab:diffusion-config, with alpha carrying
    the scale. The error is **summed over leads**, in contrast to Pi which is
    meaned over them.
    """
    if t.dim() > 1 and t.shape[0] == x0.shape[0]:
        t = t.unsqueeze(1)          # per-sample scaffolds, [B, L] -> [B, 1, L]
    diff = project(x0_hat, t) - project(x0, t)
    per_lead = (diff * diff).sum(dim=-1)
    flat = per_lead.sum(dim=-1) if per_lead.dim() > 1 else per_lead
    return flat if per_sample else flat.mean()


def ppidm_loss(score_term: torch.Tensor, phys_term: torch.Tensor,
               alpha: float = 0.1) -> torch.Tensor:
    """L_PPIDM = L_score + alpha L_phys, eq:ppidm-total. The Stage-1 objective."""
    return score_term + alpha * phys_term


def ppidm_pi_loss(score_term: torch.Tensor, phys_term: torch.Tensor,
                  pi_weights: torch.Tensor, alpha: float = 0.1,
                  beta: float = 0.5) -> torch.Tensor:
    """L_PPIDM-Pi of eq:ppidm-pi-loss, the Stage-2 objective.

        (1/n) sum_i [ L_score^(i) + alpha Pi_tilde_i^beta L_phys^(i) ]

    Every argument is per-sample and shaped ``[B]``: ``pi_weights`` because Pi is
    meaned over leads, ``phys_term`` because the physics error is summed over
    them. Passing batch-mean scalars instead would silently apply one weight to
    the whole batch.

    ``beta = 0.5`` is the value selected on validation and reported with the
    robustness results; ``beta = 1`` is only the candidate baseline. The weights
    are frozen Stage-1 quantities and are not iterated during Stage 2, so this is
    a one-step reweighting and does not claim to optimize a fixed point of Pi.
    """
    for name, tensor in (("score_term", score_term), ("phys_term", phys_term),
                         ("pi_weights", pi_weights)):
        if tensor.dim() != 1:
            raise ValueError(
                f"{name} must be per-sample and 1-D, got shape {tuple(tensor.shape)}. "
                "Pass per_sample=True to the loss terms and mean Pi over leads.")
    return (score_term + alpha * pi_weights ** beta * phys_term).mean()


# --- the Stage-1 to Stage-2 bridge -----------------------------------------

@torch.no_grad()
def cache_pi_weights(score_fn: Callable, x0: torch.Tensor, y: torch.Tensor,
                     scaffolds: torch.Tensor, sde: VPSDE,
                     generator=None) -> torch.Tensor:
    """Compute and freeze Pi_tilde from the Stage-1 model, at t_star.

    This is the coral bridge of fig:architecture. For each training pair, diffuse
    x_0 to the unit-SNR time, form the Stage-1 label-conditioned Tweedie
    reconstruction, and store Pi of that reconstruction against the label's
    scaffold. Runs under ``no_grad`` and returns a detached tensor, because these
    weights are constants for the whole of Stage 2.

    Args:
        score_fn: The frozen Stage-1 score network, called as ``score_fn(x_t, t, y)``.
        x0: Clean batch ``[B, C, L]``.
        y: Integer bin labels ``[B]``.
        scaffolds: Per-label scaffolds ``[n_bins, L]``.
        sde: The schedule.
        generator: Optional ``torch.Generator``.

    Returns:
        ``[B]`` of per-sample Pi weights, detached.
    """
    t_star = sde.t_star()
    t = torch.full((x0.shape[0],), t_star, device=x0.device, dtype=x0.dtype)
    noise = torch.randn(x0.shape, device=x0.device, dtype=x0.dtype, generator=generator)
    x_t, _, sigma = sde.marginal(x0, t, noise=noise)
    alpha = sde.alpha(t).reshape((-1,) + (1,) * (x0.dim() - 1))
    x0_hat = tweedie_denoise(x_t, score_fn(x_t, t, y), alpha, sigma)

    return plausibility_index(x0_hat, scaffolds[y].unsqueeze(1)).detach()


@torch.no_grad()
def reconstruct(score_fn: Callable, x: torch.Tensor, y: torch.Tensor, sde: VPSDE,
                generator=None) -> torch.Tensor:
    """The deployment reconstruction x_hat_0(x, y_hat; t_star) of fig:architecture.

    Identical in form to the bridge above, but called with the *Stage-2* model and
    a predicted label. Selective prediction recomputes Pi from this, never from a
    cached training weight.
    """
    t = torch.full((x.shape[0],), sde.t_star(), device=x.device, dtype=x.dtype)
    noise = torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=generator)
    x_t, _, sigma = sde.marginal(x, t, noise=noise)
    alpha = sde.alpha(t).reshape((-1,) + (1,) * (x.dim() - 1))
    return tweedie_denoise(x_t, score_fn(x_t, t, y), alpha, sigma)


# --- sampling ---------------------------------------------------------------

@torch.no_grad()
def ancestral_sample(score_fn: Callable, shape, y: torch.Tensor, sde: VPSDE,
                     n_steps: int | None = None, device=None,
                     generator=None) -> torch.Tensor:
    """Reverse-diffusion (ancestral) sampler for eq:reverse-sde.

    tab:diffusion-config specifies 1000 reverse steps. ``n_steps`` is exposed so
    tests and demos can run a short chain; the manuscript's configuration is the
    default.

    This is an unconditional-on-physics sampler: the scaffold enters training
    through L_phys and deployment through Pi, not through a guidance term in the
    reverse loop. The manuscript claims no physics-guided sampler.
    """
    steps = int(DEFAULTS["n_reverse_steps"]) if n_steps is None else int(n_steps)
    x = torch.randn(shape, device=device, generator=generator)
    ts = torch.linspace(1.0, sde.t_eps, steps + 1, device=device)
    for i in range(steps):
        t_cur = ts[i]
        dt = t_cur - ts[i + 1]
        t_batch = torch.full((shape[0],), float(t_cur), device=device, dtype=x.dtype)
        beta = sde.beta(t_cur)
        score = score_fn(x, t_batch, y)
        x = x + (0.5 * beta * x + beta * score) * dt
        if i < steps - 1:
            noise = torch.randn(x.shape, device=device, dtype=x.dtype, generator=generator)
            x = x + torch.sqrt(beta * dt) * noise
    return x
