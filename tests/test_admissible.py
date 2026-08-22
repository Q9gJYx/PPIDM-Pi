"""Residual localization, and an admissible correction family that holds by construction."""

import numpy as np
import pytest

from ppidm_pi.admissible import (
    WINDOW_NAMES,
    ReducedRankSpline,
    check_membership,
    localization_shares,
    nominate,
    phase_windows,
    update_closure,
    width_matched_null,
)
from ppidm_pi.scaffold import L


class TestPhaseWindows:
    """Boundaries come from tab:mcsharry-params, not from the data."""

    def test_five_named_windows(self):
        assert WINDOW_NAMES == ["P", "QRS", "ST", "T", "TP"]
        assert set(phase_windows()) == set(WINDOW_NAMES)

    def test_windows_partition_the_beat(self):
        """The shares of a row sum to one, which requires an exact partition."""
        stacked = np.stack([m for m in phase_windows().values()]).astype(int)
        assert np.all(stacked.sum(axis=0) == 1)

    def test_every_window_is_non_empty(self):
        assert all(m.sum() > 0 for m in phase_windows().values())

    def test_boundaries_do_not_depend_on_resolution(self):
        coarse = phase_windows(256)
        fine = phase_windows(512)
        for name in WINDOW_NAMES:
            assert abs(coarse[name].mean() - fine[name].mean()) < 0.02


class TestLocalization:
    """eq:residual-localization."""

    def test_shares_sum_to_one(self, rng):
        shares = localization_shares(rng.standard_normal(L))
        assert sum(shares.values()) == pytest.approx(1.0, abs=1e-9)

    def test_energy_concentrated_in_one_window_nominates_it(self):
        g = np.zeros(L)
        g[phase_windows()["T"]] = 1.0
        shares = localization_shares(g)
        assert shares["T"] == pytest.approx(1.0, abs=1e-9)
        assert max(shares, key=shares.get) == "T"

    def test_white_noise_shares_track_window_width(self, rng):
        """With no structure, a window's expected share is its fraction of the beat.

        Averaged over draws, not tested on one: the ST window holds 24 of 256
        samples, so a single realization scatters by several percent and would
        make this either flaky or vacuous.
        """
        widths = {k: m.mean() for k, m in phase_windows().items()}
        draws = [localization_shares(rng.standard_normal(L)) for _ in range(200)]
        for name in WINDOW_NAMES:
            mean_share = np.mean([d[name] for d in draws])
            assert abs(mean_share - widths[name]) < 0.01

    def test_null_is_width_matched(self, rng):
        nulls = width_matched_null(rng.standard_normal(L), n_draws=200, rng=rng)
        widths = {k: m.mean() for k, m in phase_windows().items()}
        order_null = sorted(nulls, key=nulls.get)
        order_width = sorted(widths, key=widths.get)
        assert order_null == order_width

    def test_nulls_do_not_sum_to_one(self, rng):
        """Each null is an upper quantile of a share, so they over-cover."""
        nulls = width_matched_null(rng.standard_normal(L), n_draws=200, rng=rng)
        assert sum(nulls.values()) > 1.0

    def test_structured_residual_beats_its_null(self, rng):
        g = 0.2 * rng.standard_normal(L)
        g[phase_windows()["T"]] += 3.0
        shares = localization_shares(g)
        nulls = width_matched_null(g, n_draws=200, rng=rng)
        assert nominate(shares, nulls) == "T"

    def test_unstructured_residual_nominates_nothing(self, rng):
        g = rng.standard_normal(L)
        nulls = {k: 1.0 for k in WINDOW_NAMES}
        assert nominate(localization_shares(g), nulls) is None


class TestAdmissibleSet:
    """eq:admissible-set. Membership holds by construction, not by penalty."""

    @pytest.fixture
    def basis(self):
        return ReducedRankSpline(c_ref=4.25, window=phase_windows()["T"], rank=2,
                                 lambda_0=0.5, lambda_2=1e6,
                                 rng=np.random.default_rng(0))

    @pytest.fixture
    def grid(self):
        return [3.0, 3.5, 4.25, 5.0, 5.5]

    def test_every_condition_holds(self, basis, grid):
        report = check_membership(basis, grid)
        assert all(report.values()), report

    def test_vanishes_at_the_reference_concentration(self, basis):
        """B(c_ref) = 0 exactly, because the basis carries no constant term."""
        assert np.linalg.norm(basis(basis.c_ref)) == pytest.approx(0.0, abs=1e-12)

    def test_support_confined_to_the_nominated_window(self, basis, grid):
        outside = ~basis.window
        for c in grid:
            assert np.allclose(basis(c)[outside], 0.0, atol=1e-12)

    def test_rank_is_capped(self, basis, grid):
        stacked = np.stack([basis(c) for c in grid])
        assert np.linalg.matrix_rank(stacked, tol=1e-9) <= basis.rank

    def test_magnitude_bound_binds(self, grid):
        tight = ReducedRankSpline(c_ref=4.25, window=phase_windows()["T"],
                                  lambda_0=1e-3, lambda_2=1e6,
                                  rng=np.random.default_rng(0))
        for c in grid:
            assert np.linalg.norm(tight(c)) <= 1e-3 * (1 + 1e-8)

    def test_rank_one_is_allowed(self, grid):
        """The accepted magnesium candidate is rank one."""
        b = ReducedRankSpline(c_ref=1.95, window=phase_windows()["T"], rank=1,
                              lambda_2=1e6, rng=np.random.default_rng(0))
        assert all(check_membership(b, [1.4, 1.95, 2.5]).values())

    def test_zero_rank_rejected(self):
        with pytest.raises(ValueError, match="rank must be at least 1"):
            ReducedRankSpline(c_ref=4.25, window=phase_windows()["T"], rank=0)

    def test_nuisance_covariates_have_no_input_path_here(self, basis):
        """The sixth structural requirement, enforced by the constructor's signature.

        Concentration is the only input a correction accepts; nuisance covariates
        must enter through a separate path.
        """
        import inspect
        params = set(inspect.signature(basis.__call__).parameters)
        assert params == {"c"}


class TestClosureUpdate:
    """eq:closure-update."""

    def test_update_adds_the_correction(self):
        def base(c):
            return np.array([1.0, 2.0])

        def delta(c):
            return np.array([0.1 * c, 0.0])

        assert np.allclose(update_closure(base, delta)(2.0), [1.2, 2.0])

    def test_update_is_identity_where_the_correction_vanishes(self):
        def base(c):
            return np.array([1.0])

        def zero(c):
            return np.array([0.0])

        assert np.allclose(update_closure(base, zero)(4.25), base(4.25))
