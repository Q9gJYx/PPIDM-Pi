"""Abstention, macro-averaged selective risk and the normalized AURC of eq:aurc."""

import numpy as np
import pytest
from paper_tables import SELECTIVE

from ppidm_pi.selective import (
    COVERAGE_GRID,
    abstain,
    aurc,
    entropy_confidence,
    fuse,
    macro_error,
    risk_coverage,
    selective_risk,
    threshold_for_coverage,
)


class TestAurc:
    """eq:aurc: trapezoid over four levels, normalized by the window width."""

    def test_constant_risk_returns_that_constant(self):
        """Normalizing by the width is what puts AURC on the scale of the risks."""
        assert aurc([0.25, 0.25, 0.25, 0.25]) == pytest.approx(0.25)

    def test_linear_risk_returns_its_midpoint(self):
        assert aurc([0.1, 0.2, 0.3, 0.4]) == pytest.approx(0.25)

    @pytest.mark.parametrize("key", list(SELECTIVE))
    def test_reproduces_every_printed_value(self, key):
        *risks, printed = SELECTIVE[key]
        assert aurc(risks) == pytest.approx(printed, abs=5e-4)

    def test_differs_from_an_unnormalized_area(self):
        """The manuscript says the two are "correspondingly not comparable".

        Written out rather than compared against a NumPy helper: ``np.trapz`` was
        removed in NumPy 2.0, and the point here is the factor of the window
        width, which is easier to see stated directly.
        """
        risks = [0.153, 0.181, 0.214, 0.249]
        width = COVERAGE_GRID[-1] - COVERAGE_GRID[0]
        unnormalized = aurc(risks) * width
        assert unnormalized == pytest.approx(0.0596, abs=5e-4)
        assert aurc(risks) / unnormalized == pytest.approx(1.0 / width, rel=1e-9)
        assert abs(aurc(risks) - unnormalized) > 0.1

    def test_grid_is_the_prespecified_four_levels(self):
        assert COVERAGE_GRID == (0.6, 0.7, 0.8, 0.9)


class TestMacroError:
    """Macro-averaging puts chance at 2/3 for three bins, whatever the prevalence."""

    def test_perfect_prediction_is_zero(self):
        y = np.array([0, 1, 2, 0, 1, 2])
        assert macro_error(y, y) == pytest.approx(0.0)

    def test_always_wrong_is_one(self):
        y = np.array([0, 1, 2])
        assert macro_error(y, np.array([1, 2, 0])) == pytest.approx(1.0)

    def test_bins_weigh_equally_regardless_of_prevalence(self):
        """A rare bin counts as much as a common one, which per-sample error would not."""
        y = np.array([0] * 90 + [1] * 5 + [2] * 5)
        pred = y.copy()
        pred[90:] = 0                       # every rare-bin sample wrong
        assert macro_error(y, pred) == pytest.approx(2.0 / 3.0)
        assert (pred != y).mean() == pytest.approx(0.10)

    def test_absent_classes_are_skipped_not_scored_as_perfect(self):
        y = np.array([0, 0, 1, 1])
        assert macro_error(y, y, n_classes=3) == pytest.approx(0.0)


class TestSelectiveRisk:
    @pytest.fixture
    def graded(self):
        """Predictions whose correctness tracks the score, so abstention should help."""
        rng = np.random.default_rng(0)
        n = 600
        y_true = rng.integers(0, 3, n)
        scores = rng.random(n)
        wrong = rng.random(n) > scores          # low score, more likely wrong
        y_pred = np.where(wrong, (y_true + 1) % 3, y_true)
        return y_true, y_pred, scores

    def test_risk_falls_as_coverage_tightens(self, graded):
        risks = risk_coverage(*graded)
        assert risks[0] < risks[-1]

    def test_threshold_retains_the_requested_fraction(self, graded):
        _y, _p, scores = graded
        for coverage in COVERAGE_GRID:
            eta = threshold_for_coverage(scores, coverage)
            assert (scores >= eta).mean() == pytest.approx(coverage, abs=0.02)

    def test_full_coverage_is_the_unselected_error(self, graded):
        y_true, y_pred, scores = graded
        assert selective_risk(y_true, y_pred, scores, 1.0) == pytest.approx(
            macro_error(y_true, y_pred))

    def test_uninformative_score_does_not_help(self, graded):
        y_true, y_pred, _ = graded
        rng = np.random.default_rng(1)
        noise = rng.random(len(y_true))
        risks = risk_coverage(y_true, y_pred, noise)
        assert abs(risks[0] - risks[-1]) < 0.06


class TestScores:
    def test_entropy_confidence_is_higher_for_a_peaked_posterior(self):
        peaked = np.array([[10.0, 0.0, 0.0]])
        flat = np.array([[0.0, 0.0, 0.0]])
        assert entropy_confidence(peaked)[0] > entropy_confidence(flat)[0]

    def test_uniform_posterior_hits_the_entropy_floor(self):
        flat = np.array([[0.0, 0.0, 0.0]])
        assert entropy_confidence(flat)[0] == pytest.approx(-np.log(3.0), abs=1e-9)

    def test_fusion_is_bounded_and_monotone_in_each_input(self):
        rng = np.random.default_rng(0)
        pi, conf = rng.random(200), rng.random(200)
        f = fuse(pi, conf)
        assert f.min() >= 0.0 and f.max() <= 1.0
        assert np.corrcoef(fuse(pi, conf, weight=1.0), pi)[0, 1] > 0.99
        assert np.corrcoef(fuse(pi, conf, weight=0.0), conf)[0, 1] > 0.99

    def test_fusion_is_invariant_to_a_monotone_rescaling(self):
        """Rank scaling means the weight does not depend on either score's units."""
        rng = np.random.default_rng(0)
        pi, conf = rng.random(100), rng.random(100)
        assert np.allclose(fuse(pi, conf), fuse(100.0 * pi + 7.0, np.exp(conf)))

    def test_abstain_masks_below_the_threshold(self):
        pi = np.array([0.1, 0.5, 0.9])
        assert list(abstain(pi, 0.5)) == [True, False, False]
