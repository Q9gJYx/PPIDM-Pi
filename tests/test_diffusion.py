"""VP-SDE coefficients, the unit-SNR time, and the two-stage reweighted objective."""

import math

import pytest
import torch

from ppidm_pi.diffusion import (
    DEFAULTS,
    VPSDE,
    ancestral_sample,
    cache_pi_weights,
    physics_loss,
    ppidm_loss,
    ppidm_pi_loss,
    reconstruct,
    score_matching_loss,
    tweedie_denoise,
)
from ppidm_pi.nets import ScoreNet1d
from ppidm_pi.plausibility import as_scaffold, plausibility_index
from ppidm_pi.scaffold import ANCHORS, L, scaffold_at


@pytest.fixture(scope="module")
def sde():
    return VPSDE()


@pytest.fixture(scope="module")
def scaffolds():
    return torch.stack([as_scaffold(scaffold_at("K+", ANCHORS["K+"][b]))
                        for b in ("Hypo", "Normal", "Hyper")])


class TestSchedule:
    """tab:diffusion-config. Linear-beta VP, not a cosine schedule."""

    def test_defaults_match_the_config_table(self):
        assert DEFAULTS["beta_min"] == 0.1
        assert DEFAULTS["beta_max"] == 20.0
        assert DEFAULTS["t_eps"] == 1e-5
        assert DEFAULTS["n_reverse_steps"] == 1000
        assert DEFAULTS["alpha_phys"] == 0.1
        assert DEFAULTS["beta_pi"] == 0.5
        assert DEFAULTS["seeds"] == (42, 123, 456, 789, 1011)

    def test_beta_is_linear_between_its_endpoints(self, sde):
        assert sde.beta(0.0) == pytest.approx(0.1)
        assert sde.beta(1.0) == pytest.approx(20.0)
        assert sde.beta(0.5) == pytest.approx(0.5 * (0.1 + 20.0))

    def test_variance_is_preserved(self, sde):
        """alpha_t^2 + sigma_t^2 = 1 at every time, which is what VP means."""
        for t in (0.0, 0.01, 0.25, 0.5, 0.99, 1.0):
            assert sde.alpha(t) ** 2 + sde.sigma(t) ** 2 == pytest.approx(1.0, abs=1e-12)

    def test_signal_decays_monotonically(self, sde):
        ts = [0.0, 0.1, 0.3, 0.6, 1.0]
        alphas = [sde.alpha(t) for t in ts]
        assert alphas == sorted(alphas, reverse=True)
        assert alphas[0] == pytest.approx(1.0)

    def test_training_times_are_drawn_from_the_specified_range(self, sde):
        t = sde.sample_t(4096)
        assert torch.all(t >= sde.t_eps) and torch.all(t <= 1.0)


class TestUnitSnrTime:
    """eq:tstar. Defined by the schedule, not tuned."""

    def test_alpha_equals_sigma_equals_one_over_root_two(self, sde):
        ts = sde.t_star()
        assert sde.alpha(ts) == pytest.approx(2 ** -0.5, abs=1e-12)
        assert sde.sigma(ts) == pytest.approx(2 ** -0.5, abs=1e-12)

    def test_closed_form_value(self, sde):
        assert sde.t_star() == pytest.approx(0.258960, abs=1e-6)

    def test_integral_of_beta_is_log_two(self, sde):
        """The defining condition: int_0^t* beta(s) ds = ln 2."""
        ts = sde.t_star()
        integral = sde.beta_min * ts + 0.5 * ts ** 2 * (sde.beta_max - sde.beta_min)
        assert integral == pytest.approx(math.log(2.0), abs=1e-12)

    def test_moves_with_the_schedule(self):
        """A different schedule puts t_star somewhere else, so the choice is not cosmetic."""
        assert VPSDE(beta_min=0.5, beta_max=10.0).t_star() != pytest.approx(
            VPSDE().t_star(), abs=1e-3)


class TestForwardProcess:
    def test_marginal_shapes(self, sde, dummy_ecg):
        t = sde.sample_t(dummy_ecg.shape[0])
        x_t, noise, sigma = sde.marginal(dummy_ecg, t)
        assert x_t.shape == dummy_ecg.shape and noise.shape == dummy_ecg.shape
        assert sigma.shape == (4, 1, 1)

    def test_at_t_star_signal_and_noise_carry_equal_weight(self, sde, dummy_ecg):
        t = torch.full((4,), sde.t_star())
        noise = torch.randn_like(dummy_ecg)
        x_t, _, _ = sde.marginal(dummy_ecg, t, noise=noise)
        expected = (dummy_ecg + noise) * (2 ** -0.5)
        assert torch.allclose(x_t, expected, atol=1e-5)


class TestLosses:
    def test_score_loss_is_zero_for_the_exact_score(self, sde, dummy_ecg):
        """The conditional score is -noise / sigma_t, so that residual vanishes."""
        t = sde.sample_t(4)
        _x_t, noise, sigma = sde.marginal(dummy_ecg, t)
        exact = -noise / sigma
        assert score_matching_loss(exact, noise, sigma).item() == pytest.approx(0.0, abs=1e-10)

    def test_score_loss_per_sample_shape(self, sde, dummy_ecg):
        t = sde.sample_t(4)
        _x_t, noise, sigma = sde.marginal(dummy_ecg, t)
        out = score_matching_loss(torch.randn_like(noise), noise, sigma, per_sample=True)
        assert out.shape == (4,)

    def test_tweedie_recovers_x0_from_the_exact_score(self, sde, dummy_ecg):
        t = torch.full((4,), 0.4)
        x_t, noise, sigma = sde.marginal(dummy_ecg, t)
        alpha = sde.alpha(t).reshape(-1, 1, 1)
        exact = -noise / sigma
        assert torch.allclose(tweedie_denoise(x_t, exact, alpha, sigma), dummy_ecg, atol=1e-4)

    def test_physics_loss_is_zero_when_projections_agree(self, dummy_ecg, scaffolds):
        t = scaffolds[1]
        assert physics_loss(dummy_ecg, dummy_ecg, t).item() == pytest.approx(0.0, abs=1e-10)

    def test_physics_loss_sums_over_leads(self, dummy_ecg, scaffolds):
        """L_phys is summed over leads, in contrast to Pi which is meaned."""
        t = scaffolds[1]
        per_sample = physics_loss(dummy_ecg, torch.zeros_like(dummy_ecg), t, per_sample=True)
        assert per_sample.shape == (4,)
        one_lead = physics_loss(dummy_ecg[:, :1], torch.zeros_like(dummy_ecg[:, :1]), t,
                                per_sample=True)
        assert torch.all(per_sample > one_lead)

    def test_ppidm_loss_adds_the_weighted_physics_term(self):
        s = torch.tensor(2.0)
        p = torch.tensor(3.0)
        assert ppidm_loss(s, p, alpha=0.1).item() == pytest.approx(2.3)


class TestPiReweightedLoss:
    """eq:ppidm-pi-loss. Every term is per-sample; this is where the old code broke."""

    def test_runs_on_twelve_lead_data(self, sde, dummy_ecg, dummy_labels, scaffolds):
        """The whole point: the headline loss must accept the shape the model produces."""
        t = sde.sample_t(4)
        _x_t, noise, sigma = sde.marginal(dummy_ecg, t)
        score = torch.randn_like(dummy_ecg)
        s_term = score_matching_loss(score, noise, sigma, per_sample=True)
        p_term = physics_loss(dummy_ecg, dummy_ecg * 0.9, scaffolds[1], per_sample=True)
        pi = plausibility_index(dummy_ecg, scaffolds[1])
        assert s_term.shape == p_term.shape == pi.shape == (4,)
        out = ppidm_pi_loss(s_term, p_term, pi)
        assert out.dim() == 0 and torch.isfinite(out)

    def test_rejects_batch_mean_scalars(self):
        """Passing reduced scalars would silently apply one weight to the whole batch."""
        with pytest.raises(ValueError, match="per-sample"):
            ppidm_pi_loss(torch.tensor(1.0), torch.tensor(1.0), torch.tensor(0.5))

    def test_low_plausibility_samples_are_downweighted(self):
        s = torch.zeros(2)
        p = torch.tensor([1.0, 1.0])
        low = ppidm_pi_loss(s, p, torch.tensor([0.01, 0.01]), alpha=1.0, beta=0.5)
        high = ppidm_pi_loss(s, p, torch.tensor([0.99, 0.99]), alpha=1.0, beta=0.5)
        assert low < high

    def test_beta_zero_recovers_unweighted_ppidm(self):
        s = torch.tensor([1.0, 2.0])
        p = torch.tensor([3.0, 4.0])
        pi = torch.tensor([0.2, 0.8])
        assert ppidm_pi_loss(s, p, pi, alpha=0.1, beta=0.0).item() == pytest.approx(
            ppidm_loss(s, p, alpha=0.1).mean().item())

    def test_selected_exponent_is_gentler_than_the_candidate_baseline(self):
        """beta = 0.5 is validation selected; beta = 1 is only the candidate baseline."""
        s = torch.zeros(2)
        p = torch.ones(2)
        pi = torch.tensor([0.1, 0.1])
        assert ppidm_pi_loss(s, p, pi, beta=0.5) > ppidm_pi_loss(s, p, pi, beta=1.0)


class TestTwoStageBridge:
    """The weights are frozen Stage-1 quantities, never iterated during Stage 2."""

    def test_cached_weights_are_detached_and_per_sample(self, sde, dummy_ecg,
                                                        dummy_labels, scaffolds):
        net = ScoreNet1d(base_channels=8, channel_mults=(1, 2))
        weights = cache_pi_weights(lambda x, t, y: net(x, t, y), dummy_ecg,
                                   dummy_labels, scaffolds, sde)
        assert weights.shape == (4,)
        assert not weights.requires_grad
        assert torch.all(weights >= 0) and torch.all(weights <= 1)

    def test_bridge_leaves_no_gradient_on_the_stage_one_model(self, sde, dummy_ecg,
                                                              dummy_labels, scaffolds):
        net = ScoreNet1d(base_channels=8, channel_mults=(1, 2))
        cache_pi_weights(lambda x, t, y: net(x, t, y), dummy_ecg, dummy_labels,
                         scaffolds, sde)
        assert all(p.grad is None for p in net.parameters())

    def test_deployment_reconstruction_has_the_input_shape(self, sde, dummy_ecg,
                                                           dummy_labels):
        net = ScoreNet1d(base_channels=8, channel_mults=(1, 2))
        out = reconstruct(lambda x, t, y: net(x, t, y), dummy_ecg, dummy_labels, sde)
        assert out.shape == dummy_ecg.shape and torch.all(torch.isfinite(out))


class TestSampler:
    def test_short_chain_returns_the_requested_shape(self, sde, dummy_labels):
        net = ScoreNet1d(base_channels=8, channel_mults=(1, 2))
        out = ancestral_sample(lambda x, t, y: net(x, t, y), (4, 12, L),
                               dummy_labels, sde, n_steps=5)
        assert out.shape == (4, 12, L) and torch.all(torch.isfinite(out))
