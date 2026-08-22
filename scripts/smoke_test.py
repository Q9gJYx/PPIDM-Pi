#!/usr/bin/env python3
"""The demo notebook's claims, without Jupyter, matplotlib or a network connection.

Mirrors ``notebooks/demo_ppidm_pi.ipynb`` step for step so the same assertions run
in CI and from a bare checkout. Every check is an invariant or a published value,
never a golden number produced by this script itself.

Usage:
    python scripts/smoke_test.py
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import torch

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from ppidm_pi.diffusion import (  # noqa: E402
    VPSDE,
    physics_loss,
    ppidm_pi_loss,
    score_matching_loss,
)
from ppidm_pi.ecg import LEADS, load_ptbxl_beats  # noqa: E402
from ppidm_pi.geometry import convergence, lobe_energy_budget, projective_geometry  # noqa: E402
from ppidm_pi.plausibility import (  # noqa: E402
    as_scaffold,
    cos2,
    isotropic_null,
    null_excess,
    plausibility_index,
    plausibility_per_lead,
    plausibility_subspace,
    subspace_projector,
)
from ppidm_pi.scaffold import ANCHORS, L, canonical_waveform, scaffold_at  # noqa: E402
from ppidm_pi.selective import aurc  # noqa: E402

SEED = 42


def step(n: int, total: int, label: str) -> None:
    print(f"[{n}/{total}] {label}")


def main() -> int:
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    total = 7

    step(1, total, "the executable scaffold")
    t_np = canonical_waveform()
    norm_sq = float(t_np @ t_np)
    assert abs(norm_sq - 0.211784) < 5e-7, norm_sq
    budget = lobe_energy_budget()
    assert abs(budget["lobes"]["T"]["energy_fraction"] - 0.0432) < 5e-5
    assert abs(budget["R_over_T_energy"] - 26.9) < 0.05
    print(f"      ||t||^2 = {norm_sq:.6f}, T lobe carries "
          f"{budget['lobes']['T']['energy_fraction']:.4f} of it, R:T energy "
          f"{budget['R_over_T_energy']:.1f}")

    step(2, total, "Pi is a squared cosine")
    t = as_scaffold(t_np)
    x = torch.randn(8, 12, L)
    assert torch.allclose(plausibility_per_lead(x, t), cos2(x, t), atol=1e-6)
    pi = plausibility_index(x, t)
    assert pi.shape == (8,), pi.shape
    assert torch.allclose(plausibility_index(3.7 * x, t), pi, atol=1e-6)
    assert torch.allclose(plausibility_index(x, 5.1 * t), pi, atol=1e-6)
    print("      Pi == cos^2, scale invariant in both arguments, one scalar per sample")

    step(3, total, "the scaffold meets a real heart")
    # The only check here that the scaffold could actually fail: every other
    # signal in this repository came out of the scaffold itself.
    beats = torch.from_numpy(load_ptbxl_beats())
    t_dc = t - t.mean()          # the beats are DC-removed, so the scaffold must be
    pi_real = plausibility_index(beats, t_dc).mean().item()
    quarter = plausibility_index(torch.roll(beats, L // 4, dims=-1), t_dc).mean().item()
    by_lead = dict(zip(LEADS, plausibility_per_lead(beats, t_dc).mean(0).tolist(), strict=True))
    assert pi_real > 0.05 > isotropic_null(1, L), pi_real
    assert quarter < pi_real / 3, (pi_real, quarter)
    assert by_lead["II"] > by_lead["V2"], by_lead
    print(f"      {len(beats)} PTB-XL beats: mean Pi {pi_real:.4f}, null excess "
          f"{null_excess(pi_real, 1, L):+.4f} against a {isotropic_null(1, L):.4f} null")
    print(f"      a quarter-beat phase error drops it to {quarter:.4f}; "
          f"lead II {by_lead['II']:.3f} beats V2 {by_lead['V2']:.3f}")

    step(4, total, "raw Pi rewards rank; null excess does not")
    aligned = t + 0.1 * (t.norm() / np.sqrt(L)) * torch.randn(64, L)
    pi_true = plausibility_index(aligned, t, leads=False).mean().item()
    big = subspace_projector(torch.randn(L, 16))
    pi_big = plausibility_subspace(torch.randn(64, L), big).mean().item()
    assert abs(pi_big - isotropic_null(16, L)) < 0.05, pi_big
    assert null_excess(pi_true, 1, L) > null_excess(pi_big, 16, L)
    degenerate = projective_geometry("K+")["delta_P_rank2"]
    assert degenerate < 1e-9, degenerate
    print(f"      rank-16 random subspace scores {pi_big:.4f} on noise against a "
          f"{isotropic_null(16, L):.4f} null")
    print(f"      K+ rank-two scaffold is exactly label-degenerate: "
          f"||P1-P2||_2 = {degenerate:.2e}")

    step(5, total, "adequacy is not identifiability")
    published = {"K+": (0.00020598, 0.043507), "Ca2+": (1.307e-05, 0.000248),
                 "Mg2+": (0.00014653, 0.084217)}
    for analyte, (want_j, want_a) in published.items():
        got = convergence(analyte)
        assert abs(got["J"] - want_j) / want_j < 1e-4, (analyte, got["J"])
        assert abs(got["A"] - want_a) < 5e-6, (analyte, got["A"])
        assert got["J_rel_spread"] < 5e-5 and got["A_abs_spread"] < 2e-7
    assert convergence("Mg2+")["A"] > convergence("K+")["A"]
    print("      J and A reproduce Appendix B for all three analytes")
    print("      Mg2+ aligns best (A = 0.0842) and is the one gate that fails")

    step(6, total, "the unit-SNR time is defined, not tuned")
    sde = VPSDE()
    t_star = sde.t_star()
    assert abs(sde.alpha(t_star) - 2 ** -0.5) < 1e-12
    assert abs(sde.sigma(t_star) - 2 ** -0.5) < 1e-12
    print(f"      t* = {t_star:.6f} gives alpha = sigma = {sde.alpha(t_star):.10f}")

    step(7, total, "the Pi-reweighted objective runs on 12-lead data")
    scaf = as_scaffold(scaffold_at("K+", ANCHORS["K+"]["Normal"]))
    x0 = scaf.expand(4, 12, L) + 0.05 * torch.randn(4, 12, L)
    times = sde.sample_t(4)
    _x_t, noise, sigma = sde.marginal(x0, times)
    s_term = score_matching_loss(torch.randn_like(x0), noise, sigma, per_sample=True)
    p_term = physics_loss(x0, 0.9 * x0, scaf, per_sample=True)
    weights = plausibility_index(x0, scaf)
    assert s_term.shape == p_term.shape == weights.shape == (4,)
    loss = ppidm_pi_loss(s_term, p_term, weights, alpha=0.1, beta=0.5)
    assert torch.isfinite(loss)
    printed = {"K+ confidence": ([0.153, 0.181, 0.214, 0.249], 0.199),
               "K+ fused": ([0.132, 0.166, 0.205, 0.246], 0.187)}
    for name, (risks, want) in printed.items():
        assert abs(aurc(risks) - want) < 5e-4, name
    print(f"      L_PPIDM-Pi = {loss.item():.4f} on [4, 12, 256] input")
    print("      AURC recomputes the published K+ rows from their four risks")

    print("\nSmoke test passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
