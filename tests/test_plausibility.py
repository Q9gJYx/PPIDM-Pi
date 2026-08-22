"""Pi: the cosine identity, the nulls it has to beat, and order-free aggregation."""

import numpy as np
import pytest
import torch

from ppidm_pi.plausibility import (
    as_scaffold,
    cos2,
    empirical_null_excess,
    isotropic_null,
    multibeat_plausibility,
    null_excess,
    plausibility_index,
    plausibility_per_lead,
    plausibility_subspace,
    plausibility_whitened,
    project,
    projective_distance,
    residual,
    subspace_projector,
)
from ppidm_pi.scaffold import L, scaffold_at


@pytest.fixture(scope="module")
def t_k():
    return as_scaffold(scaffold_at("K+", 4.25))


class TestCosineIdentity:
    """Proposition "cosine", eq:pi-cosine. Everything else about Pi follows from this."""

    def test_pi_equals_squared_cosine(self, t_k, dummy_ecg):
        assert torch.allclose(plausibility_per_lead(dummy_ecg, t_k),
                              cos2(dummy_ecg, t_k), atol=1e-6)

    def test_orthogonal_decomposition_is_pythagorean(self, t_k, dummy_ecg):
        """||K||^2 + ||U||^2 = ||x||^2, which is what lets eq:pi-def simplify."""
        k, u = project(dummy_ecg, t_k), residual(dummy_ecg, t_k)
        assert torch.allclose((k * k).sum(-1) + (u * u).sum(-1),
                              (dummy_ecg * dummy_ecg).sum(-1), rtol=1e-4)

    def test_residual_is_orthogonal_to_the_scaffold(self, t_k, dummy_ecg):
        u = residual(dummy_ecg, t_k)
        assert torch.allclose((u * t_k).sum(-1), torch.zeros(u.shape[:-1]), atol=1e-4)

    def test_projection_is_idempotent(self, t_k, dummy_ecg):
        k = project(dummy_ecg, t_k)
        assert torch.allclose(project(k, t_k), k, atol=1e-5)

    def test_scale_invariant_in_the_signal(self, t_k, dummy_ecg):
        base = plausibility_index(dummy_ecg, t_k)
        assert torch.allclose(plausibility_index(3.7 * dummy_ecg, t_k), base, atol=1e-6)

    def test_scale_invariant_in_the_scaffold(self, t_k, dummy_ecg):
        base = plausibility_index(dummy_ecg, t_k)
        assert torch.allclose(plausibility_index(dummy_ecg, 5.1 * t_k), base, atol=1e-6)

    def test_one_exactly_when_collinear(self, t_k):
        assert plausibility_index(t_k.expand(1, 1, L), t_k).item() == pytest.approx(1.0, abs=1e-6)

    def test_zero_exactly_when_orthogonal(self, t_k):
        x = torch.randn(1, 1, L)
        x = x - (x * t_k).sum(-1, keepdim=True) / (t_k * t_k).sum() * t_k
        assert plausibility_index(x, t_k).item() == pytest.approx(0.0, abs=1e-6)

    def test_bounded_in_the_unit_interval(self, t_k, dummy_ecg):
        pi = plausibility_index(dummy_ecg, t_k)
        assert torch.all(pi >= 0.0) and torch.all(pi <= 1.0)


class TestLeadHandling:
    """eq:projection-leadwise: per lead, then a mean for the sample-level index."""

    def test_sample_level_pi_is_one_scalar_per_sample(self, t_k, dummy_ecg):
        assert plausibility_index(dummy_ecg, t_k).shape == (4,)

    def test_per_lead_keeps_the_lead_axis(self, t_k, dummy_ecg):
        assert plausibility_per_lead(dummy_ecg, t_k).shape == (4, 12)

    def test_sample_level_is_the_mean_over_leads(self, t_k, dummy_ecg):
        assert torch.allclose(plausibility_index(dummy_ecg, t_k),
                              plausibility_per_lead(dummy_ecg, t_k).mean(-1), atol=1e-7)

    def test_one_shared_temporal_scaffold_across_leads(self, t_k, dummy_ecg):
        """Every lead is projected onto the same t(y); no lead-specific scaffold.

        Checked by collinearity rather than an elementwise ratio, because t(y) is
        near zero across the TP baseline and a ratio there is meaningless.
        """
        k = project(dummy_ecg, t_k)
        for lead in range(12):
            assert cos2(k[0, lead], t_k).item() == pytest.approx(1.0, abs=1e-5)


class TestNulls:
    """eq:rank-null. Raw Pi is never the comparison; null excess is."""

    def test_isotropic_null_is_rank_over_length(self):
        assert isotropic_null(1, 256) == pytest.approx(1 / 256)
        assert isotropic_null(8, 256) == pytest.approx(8 / 256)

    def test_rank_one_null_at_paper_length(self):
        """At L = 256 a rank-one scaffold has to beat about 0.004 before it counts."""
        assert isotropic_null(1, L) == pytest.approx(0.0039, abs=1e-4)

    @pytest.mark.parametrize("rank", [1, 2, 4, 8, 16])
    def test_expected_pi_on_the_sphere_matches_the_null(self, rank):
        """Monte-Carlo check that E[Pi_S] = r / L for a uniform direction."""
        torch.manual_seed(0)
        length, n = 64, 4000
        basis = torch.randn(length, rank)
        p = subspace_projector(basis)
        x = torch.randn(n, length)
        mean_pi = plausibility_subspace(x, p).mean().item()
        se = plausibility_subspace(x, p).std().item() / np.sqrt(n)
        assert abs(mean_pi - rank / length) < 4 * se

    def test_a_bigger_random_subspace_beats_a_true_rank_one_scaffold(self, t_k):
        """The whole reason null excess exists: rank alone buys raw Pi.

        A rank-16 subspace with no relationship to the data scores higher than the
        true rank-one scaffold, and null excess reverses the verdict.
        """
        torch.manual_seed(0)
        x = t_k.expand(64, L) + 4.0 * torch.randn(64, L)
        pi_true = plausibility_index(x, t_k, leads=False).mean().item()
        big = subspace_projector(torch.randn(L, 16))
        pi_big = plausibility_subspace(x, big).mean().item()
        assert pi_big > pi_true
        assert null_excess(pi_true, 1, L) > null_excess(pi_big, 16, L)

    def test_null_excess_of_a_matched_random_subspace_is_about_zero(self):
        torch.manual_seed(0)
        length, rank = 64, 4
        p = subspace_projector(torch.randn(length, rank))
        x = torch.randn(2000, length)
        excess = null_excess(plausibility_subspace(x, p).mean().item(), rank, length)
        assert abs(excess) < 0.01

    def test_empirical_null_excess_is_positive_for_an_aligned_scaffold(self, t_k):
        """Noise is scaled to the scaffold's own root-mean-square, not to 1.

        ||t||^2 is about 0.21 over 256 samples, so an absolute noise level that
        looks small against a unit signal is an order of magnitude larger than
        the scaffold it is supposed to perturb.
        """
        torch.manual_seed(0)
        rms = (t_k.norm() / np.sqrt(L)).item()
        x = (t_k + 0.1 * rms * torch.randn(16, L)).unsqueeze(1)
        excess = empirical_null_excess(x, t_k, torch.eye(L), n_draws=24)
        assert excess.mean().item() > 0.5

    def test_empirical_null_excess_is_about_zero_for_noise(self, t_k):
        torch.manual_seed(0)
        x = torch.randn(16, 1, L)
        excess = empirical_null_excess(x, t_k, torch.eye(L), n_draws=64)
        assert abs(excess.mean().item()) < 0.02


class TestWhitened:
    """eq:pi-whitened."""

    def test_reduces_to_isotropic_pi_under_a_scalar_covariance(self, t_k):
        torch.manual_seed(0)
        x = torch.randn(8, L)
        plain = plausibility_index(x, t_k, leads=False)
        white = plausibility_whitened(x, t_k, 0.4 * torch.eye(L))
        assert torch.allclose(plain, white, atol=1e-4)


class TestProjectiveDistance:
    """eq:degeneracy and corollary "uninformative"."""

    def test_zero_for_collinear_scaffolds(self, t_k):
        """d_P vanishes for collinear scaffolds, whatever the sign or scale.

        The tolerance reflects the arithmetic, not the identity. d_P takes a
        square root of (1 - rho), and at float32 rho lands a few times 1e-7 below
        one, which the square root turns into a few times 1e-4. The double
        precision case below pins the identity itself.
        """
        assert projective_distance(t_k, -2.0 * t_k).item() == pytest.approx(0.0, abs=2e-3)

    def test_zero_for_collinear_scaffolds_in_double_precision(self, t_k):
        d = projective_distance(t_k.double(), -2.0 * t_k.double())
        assert d.item() == pytest.approx(0.0, abs=1e-7)

    def test_maximal_for_orthogonal_scaffolds(self):
        a = torch.zeros(8)
        b = torch.zeros(8)
        a[0], b[1] = 1.0, 1.0
        assert projective_distance(a, b).item() == pytest.approx(np.sqrt(2.0), abs=1e-6)

    def test_uninformative_when_every_label_shares_a_line(self, t_k):
        """Corollary "uninformative": Pi is then constant in y, however well it aligns."""
        torch.manual_seed(0)
        x = torch.randn(8, L)
        pi_a = plausibility_index(x, t_k, leads=False)
        pi_b = plausibility_index(x, -3.0 * t_k, leads=False)
        assert torch.allclose(pi_a, pi_b, atol=1e-6)


class TestMultibeat:
    """Proposition "multibeat", eq:multibeat, and corollary "variability blind"."""

    @pytest.fixture
    def beats(self, t_k):
        torch.manual_seed(0)
        return t_k.expand(6, 12, L) + 0.2 * torch.randn(6, 12, L)

    def test_weighted_form_equals_the_covariance_form(self, beats, t_k):
        r = multibeat_plausibility(beats, t_k)
        lhs = r["pi_M"]
        weights, pis = r["weights"], r["pi_per_beat"]
        rhs = r["pi_bar"] + len(pis) * ((weights - weights.mean()) * (pis - pis.mean())).mean()
        assert lhs.item() == pytest.approx(rhs.item(), abs=1e-6)

    def test_kappa_phi_identity(self, beats, t_k):
        """Pi^(M) = (Pi^(1) + kappa phi(u)) / (1 + kappa), the second form of eq:multibeat."""
        r = multibeat_plausibility(beats, t_k)
        pred = (r["pi_mean_beat"] + r["kappa"] * r["phi"]) / (1.0 + r["kappa"])
        assert pred.item() == pytest.approx(r["pi_M"].item(), abs=0.02)

    def test_permutation_invariant_in_beat_index(self, beats, t_k):
        """A static rank-one scaffold cannot tell alternans from a permuted sequence."""
        a = multibeat_plausibility(beats, t_k)
        b = multibeat_plausibility(beats[torch.randperm(beats.shape[0])], t_k)
        assert a["pi_M"].item() == pytest.approx(b["pi_M"].item(), abs=1e-6)
        assert a["kappa"].item() == pytest.approx(b["kappa"].item(), abs=1e-6)
        assert a["phi"].item() == pytest.approx(b["phi"].item(), abs=1e-6)

    def test_phi_is_bounded(self, beats, t_k):
        """0 <= phi(u) <= 1, corollary "variability blind"."""
        phi = multibeat_plausibility(beats, t_k)["phi"].item()
        assert 0.0 <= phi <= 1.0

    def test_weights_sum_to_one(self, beats, t_k):
        w = multibeat_plausibility(beats, t_k)["weights"]
        assert w.sum().item() == pytest.approx(1.0, abs=1e-6)
