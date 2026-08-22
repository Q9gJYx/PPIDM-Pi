"""The executable scaffold: canonical parameters, the closure, and lobe linearity."""

import numpy as np
import pytest
from paper_tables import LOBE_BUDGET, NORM_T_SQUARED

from ppidm_pi.scaffold import (
    A_I,
    ANALYTES,
    ANCHORS,
    B_I,
    BIN_ORDER,
    HEART_RATE,
    T_IDX,
    THETA,
    WAVES,
    L,
    angular_frequency,
    canonical_waveform,
    closure,
    lobe_contribution,
    scaffold_at,
    waveform,
    wrap_pi,
)


class TestCanonicalParameters:
    """tab:mcsharry-params, McSharry et al. (2003) Table 1."""

    def test_lobe_angles(self):
        expected = [-np.pi / 3, -np.pi / 12, 0.0, np.pi / 12, np.pi / 2]
        assert np.allclose(THETA, expected)

    def test_amplitudes_and_widths(self):
        assert np.allclose(A_I, [1.2, -5.0, 30.0, -7.5, 0.75])
        assert np.allclose(B_I, [0.25, 0.1, 0.1, 0.1, 0.4])

    def test_five_lobes_in_order(self):
        assert WAVES == ["P", "Q", "R", "S", "T"]
        assert T_IDX == 4

    def test_beat_length(self):
        assert L == 256

    def test_heart_rate_is_sixty_so_omega_is_two_pi(self):
        """eq:omega-hr with the scaffold's fixed HR. Not 72; the closure is specified at 60."""
        assert HEART_RATE == 60.0
        assert angular_frequency() == pytest.approx(2.0 * np.pi)


class TestPhaseWrap:
    def test_wraps_into_half_open_interval(self):
        x = np.linspace(-10, 10, 1001)
        w = wrap_pi(x)
        assert np.all(w >= -np.pi) and np.all(w < np.pi)

    def test_is_identity_inside_the_interval(self):
        x = np.linspace(-np.pi + 1e-9, np.pi - 1e-9, 101)
        assert np.allclose(wrap_pi(x), x)


class TestClosure:
    """eq:closure-rules. Additive, one channel per analyte, only the T lobe moves."""

    @pytest.mark.parametrize("analyte", list(ANALYTES))
    def test_reference_recovers_canonical_morphology(self, analyte):
        """eq:closure-family requires q_0(c_ref) = q_ref."""
        a, b, th = closure(analyte, ANALYTES[analyte]["c_ref"])
        assert np.allclose(a, A_I) and np.allclose(b, B_I) and np.allclose(th, THETA)

    @pytest.mark.parametrize("analyte", list(ANALYTES))
    def test_only_the_t_lobe_moves(self, analyte):
        a, b, th = closure(analyte, ANALYTES[analyte]["c_ref"] + 1.0)
        for i in range(len(WAVES)):
            if i == T_IDX:
                continue
            assert a[i] == A_I[i] and b[i] == B_I[i] and th[i] == THETA[i]

    def test_potassium_slope(self):
        """a_T(c) = a_T_ref + 0.1125 (c - 4.25), eq:k-rule."""
        a, _, _ = closure("K+", 5.25)
        assert a[T_IDX] == pytest.approx(A_I[T_IDX] + 0.1125)

    def test_calcium_slope_is_negative_and_on_phase(self):
        """theta_T(c) = wrap[theta_T_ref - 0.020 (c - 9.50)], eq:ca-rule."""
        _, _, th = closure("Ca2+", 10.5)
        assert th[T_IDX] == pytest.approx(THETA[T_IDX] - 0.020)
        assert th[T_IDX] < THETA[T_IDX]

    def test_magnesium_slope(self):
        """b_T(c) = b_T_ref + 0.020 (c - 1.95), eq:mg-rule."""
        _, b, _ = closure("Mg2+", 2.95)
        assert b[T_IDX] == pytest.approx(B_I[T_IDX] + 0.020)

    @pytest.mark.parametrize("analyte", list(ANALYTES))
    def test_response_is_affine_in_concentration(self, analyte):
        """The initial closure is affine, so equal steps give equal parameter changes."""
        c0 = ANALYTES[analyte]["c_ref"]
        p1 = np.concatenate(closure(analyte, c0 + 1.0))
        p2 = np.concatenate(closure(analyte, c0 + 2.0))
        p0 = np.concatenate(closure(analyte, c0))
        assert np.allclose(p2 - p1, p1 - p0)

    def test_unknown_analyte_raises(self):
        with pytest.raises(ValueError, match="Unknown analyte"):
            closure("Na+", 140.0)


class TestGenerator:
    """eq:mcsharry, the fixed McSharry limit cycle."""

    def test_output_length(self, canonical):
        assert canonical.shape == (L,)

    def test_norm_matches_appendix_b(self, canonical):
        assert float(canonical @ canonical) == pytest.approx(NORM_T_SQUARED, abs=5e-7)

    @pytest.mark.parametrize("wave", WAVES)
    def test_lobe_peak_matches_appendix_b(self, wave):
        """Peak |z| per lobe, against the values Appendix B tabulates.

        The forcing coefficients are not waveform amplitudes. a_R / a_T = 40, but
        after integration the peak heights differ by only 2.6, because the forcing
        is a derivative of a Gaussian and the R lobe is narrow. For the same
        reason the integrated peak sits past the lobe centre rather than on it.
        """
        peak = float(np.abs(lobe_contribution("K+", 4.25, wave)).max())
        assert peak == pytest.approx(LOBE_BUDGET[wave][1], abs=5e-6)

    def test_r_lobe_is_the_largest_excursion(self):
        peaks = {w: float(np.abs(lobe_contribution("K+", 4.25, w)).max()) for w in WAVES}
        assert max(peaks, key=peaks.get) == "R"

    def test_finite_everywhere(self, canonical):
        assert np.all(np.isfinite(canonical))

    def test_resolution_is_a_refinement_not_a_different_waveform(self):
        """Sampling at 512 points hits the same values at every other index."""
        coarse = canonical_waveform(n_eval=256)
        fine = canonical_waveform(n_eval=512)
        assert np.allclose(coarse, fine[::2], atol=1e-6)


class TestLobeLinearity:
    """z is linear in the lobe amplitudes, which Appendix B relies on twice."""

    def test_isolation_is_exact(self):
        """Subtracting the a_T = 0 waveform removes P, Q, R and S without approximation."""
        a, b, th = closure("K+", 4.25)
        a_no_t = a.copy()
        a_no_t[T_IDX] = 0.0
        full = waveform(a, b, th)
        rest = waveform(a_no_t, b, th)
        t_only = lobe_contribution("K+", 4.25, "T")
        assert np.allclose(full - rest, t_only, atol=1e-9)

    def test_superposition_of_all_five_lobes(self):
        """The five isolated contributions sum back to the full waveform."""
        total = sum(lobe_contribution("K+", 4.25, w) for w in WAVES)
        assert np.allclose(total, canonical_waveform(), atol=1e-8)

    def test_amplitude_tangent_is_concentration_independent(self):
        """t'(c) = s_K w_T is the same vector at every c, for the amplitude channel.

        This is what makes the rank-two potassium scaffold exactly degenerate.
        """
        h = 0.025
        d_low = (scaffold_at("K+", 3.0 + h) - scaffold_at("K+", 3.0 - h)) / (2 * h)
        d_high = (scaffold_at("K+", 5.5 + h) - scaffold_at("K+", 5.5 - h)) / (2 * h)
        assert np.allclose(d_low, d_high, atol=1e-9)


class TestBinAnchors:
    """The three prespecified concentrations per analyte."""

    @pytest.mark.parametrize("analyte", list(ANCHORS))
    def test_normal_anchor_is_the_reference(self, analyte):
        assert ANCHORS[analyte]["Normal"] == ANALYTES[analyte]["c_ref"]

    @pytest.mark.parametrize("analyte", list(ANCHORS))
    def test_anchors_are_ordered(self, analyte):
        values = [ANCHORS[analyte][b] for b in BIN_ORDER]
        assert values == sorted(values)

    def test_magnesium_anchors_are_in_mg_per_dl(self):
        """Magnesium is mg/dL throughout: reference 1.95, not an mEq/L value."""
        assert ANCHORS["Mg2+"] == {"Hypo": 1.40, "Normal": 1.95, "Hyper": 2.50}
        assert ANALYTES["Mg2+"]["unit"] == "mg/dL"

    def test_potassium_is_the_only_meq_analyte(self):
        units = {k: v["unit"] for k, v in ANALYTES.items()}
        assert units == {"K+": "mEq/L", "Ca2+": "mg/dL", "Mg2+": "mg/dL"}
