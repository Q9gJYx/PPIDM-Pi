"""Appendix B: tangent geometry, the lobe budget and projective separation.

These are the manuscript's published numbers, reproduced to the precision it
reports them at. If any of these move, the repository and the paper have
diverged.
"""

from functools import lru_cache

import numpy as np
import pytest
from paper_tables import (
    LOBE_BUDGET,
    NORM_T_SQUARED,
    PROJECTIVE_D_P,
    PROJECTIVE_RANK2,
    R_OVER_T_ENERGY,
    R_OVER_T_PEAK,
    SCAFFOLD_GEOMETRY,
    T_LOBE_ENERGY_FRACTION,
)

from ppidm_pi.geometry import (
    A_ABS_SPREAD_TOL,
    DGAUSS_CONSTANT,
    J_REL_SPREAD_TOL,
    LOBE_CONSTANT,
    STEPS,
    convergence,
    direction_change,
    fisher,
    fisher_anisotropic,
    lobe_energy_budget,
    lobe_reference,
    projective_geometry,
    tangent,
)
from ppidm_pi.scaffold import scaffold_at

# These integrate the scaffold and are called by many parametrized cases, so they
# are memoized here rather than recomputed. The library itself stays cache-free.
convergence = lru_cache(maxsize=None)(convergence)
projective_geometry = lru_cache(maxsize=None)(projective_geometry)
lobe_energy_budget = lru_cache(maxsize=None)(lobe_energy_budget)
lobe_reference = lru_cache(maxsize=None)(lobe_reference)
direction_change = lru_cache(maxsize=None)(direction_change)


class TestLobeReference:
    """eq:channel-alignment and the forcing actually used, to six decimals."""

    def test_gaussian_lobe_gives_one_third_zero(self):
        g = lobe_reference()["gaussian"]
        assert g["amplitude"] == pytest.approx(1.0, abs=1e-6)
        assert g["width"] == pytest.approx(1.0 / 3.0, abs=1e-6)
        assert g["phase"] == pytest.approx(0.0, abs=1e-6)

    def test_derivative_of_gaussian_gives_three_fifths(self):
        """The forcing in eq:mcsharry-z is a derivative of a Gaussian, so width is 3/5."""
        d = lobe_reference()["derivative_of_gaussian"]
        assert d["amplitude"] == pytest.approx(1.0, abs=1e-6)
        assert d["width"] == pytest.approx(3.0 / 5.0, abs=1e-6)
        assert d["phase"] == pytest.approx(0.0, abs=1e-6)

    def test_module_constants_agree_with_the_computation(self):
        g, d = lobe_reference()["gaussian"], lobe_reference()["derivative_of_gaussian"]
        for channel in ("amplitude", "width", "phase"):
            assert g[channel] == pytest.approx(LOBE_CONSTANT[channel], abs=1e-6)
            assert d[channel] == pytest.approx(DGAUSS_CONSTANT[channel], abs=1e-6)


class TestTangentGeometry:
    """J and A for the full integrated scaffold, not an isolated lobe."""

    @pytest.mark.parametrize("analyte", list(SCAFFOLD_GEOMETRY))
    def test_j_matches_appendix_b(self, analyte):
        got = convergence(analyte)["J"]
        assert got == pytest.approx(SCAFFOLD_GEOMETRY[analyte]["J"], rel=1e-4)

    @pytest.mark.parametrize("analyte", list(SCAFFOLD_GEOMETRY))
    def test_alignment_matches_appendix_b(self, analyte):
        got = convergence(analyte)["A"]
        assert got == pytest.approx(SCAFFOLD_GEOMETRY[analyte]["A"], abs=5e-6)

    @pytest.mark.parametrize("analyte", list(SCAFFOLD_GEOMETRY))
    def test_normalized_j_matches_appendix_b(self, analyte):
        got = convergence(analyte)["J_normalized"]
        assert got == pytest.approx(SCAFFOLD_GEOMETRY[analyte]["J_norm"], rel=1e-4)

    @pytest.mark.parametrize("analyte", list(STEPS))
    def test_convergence_tolerances_are_met(self, analyte):
        """The manuscript states J converges to below 5e-5 and A to below 2e-7."""
        c = convergence(analyte)
        assert c["J_rel_spread"] < J_REL_SPREAD_TOL
        assert c["A_abs_spread"] < A_ABS_SPREAD_TOL

    def test_lobe_constants_do_not_transfer_to_the_full_scaffold(self):
        """The point of Appendix B: 1, 1/3, 0 does not survive integration.

        The amplitude channel would be 1 for an isolated lobe and is 0.0435 here,
        because the full waveform also contains P, Q, R and S while the derivative
        touches only T.
        """
        assert convergence("K+")["A"] < 0.05         # against a lobe constant of 1
        assert convergence("Mg2+")["A"] < 0.10       # against 1/3, or 3/5 for the forcing

    def test_magnesium_aligns_better_than_potassium(self):
        """Alignment and identifiability are different quantities.

        Magnesium's width channel has the highest tangent alignment of the three
        and the lowest empirical I_Sigma in tab:scaffold-validation. Alignment
        alone certifies nothing about inversion.
        """
        assert convergence("Mg2+")["A"] > convergence("K+")["A"]


class TestFisher:
    """eq:fisher and eq:fisher-anisotropic."""

    def test_isotropic_fisher_scales_as_inverse_variance(self):
        dt = tangent("K+", 4.25, 0.025)
        assert fisher(dt, 1.0) == pytest.approx(float(dt @ dt))
        assert fisher(dt, 2.0) == pytest.approx(fisher(dt, 1.0) / 4.0)

    def test_anisotropic_reduces_to_one_under_isotropy(self):
        """The common-scale convention makes I_Sigma / I equal 1 when Sigma is scalar."""
        dt = tangent("K+", 4.25, 0.025)
        cov = 0.7 * np.eye(len(dt))
        assert fisher_anisotropic(dt, cov) == pytest.approx(1.0, abs=1e-8)

    def test_anisotropic_rewards_a_tangent_in_a_quiet_direction(self):
        """Whitening favours a tangent that points where the residual is small."""
        dt = np.zeros(8)
        dt[0] = 1.0
        quiet = np.diag([0.01] + [1.0] * 7)
        noisy = np.diag([10.0] + [1.0] * 7)
        assert fisher_anisotropic(dt, quiet) > fisher_anisotropic(dt, noisy)


class TestLobeEnergyBudget:
    def test_total_norm(self):
        assert lobe_energy_budget()["norm_sq"] == pytest.approx(NORM_T_SQUARED, abs=5e-7)

    @pytest.mark.parametrize("wave", list(LOBE_BUDGET))
    def test_energy_fraction_matches_appendix_b(self, wave):
        got = lobe_energy_budget()["lobes"][wave]["energy_fraction"]
        assert got == pytest.approx(LOBE_BUDGET[wave][3], abs=5e-5)

    def test_t_lobe_carries_about_four_percent(self):
        """4.3% of ||t||^2, which is what predicts A ~ 0.043 for the amplitude tangent."""
        budget = lobe_energy_budget()
        frac = budget["lobes"]["T"]["energy_fraction"]
        assert frac == pytest.approx(T_LOBE_ENERGY_FRACTION, abs=5e-5)
        assert convergence("K+")["A"] == pytest.approx(frac, abs=2e-3)

    def test_r_to_t_ratios(self):
        """a_R / a_T is 40, but the integrated ratios are 26.9 in energy and 2.60 in peak."""
        budget = lobe_energy_budget()
        assert budget["R_over_T_energy"] == pytest.approx(R_OVER_T_ENERGY, abs=0.05)
        assert budget["R_over_T_peak"] == pytest.approx(R_OVER_T_PEAK, abs=5e-3)


class TestProjectiveSeparation:
    """eq:degeneracy at rank one, eq:projector-bound at rank two."""

    @pytest.mark.parametrize("analyte", list(PROJECTIVE_D_P))
    def test_chordal_distances_match_appendix_b(self, analyte):
        got = projective_geometry(analyte)["d_P"]
        for pair, want in PROJECTIVE_D_P[analyte].items():
            assert got[pair] == pytest.approx(want, abs=5e-5)

    @pytest.mark.parametrize("analyte", list(PROJECTIVE_RANK2))
    def test_rank_two_distances_match_appendix_b(self, analyte):
        got = projective_geometry(analyte)["projector_distance_rank2"]
        for pair, want in PROJECTIVE_RANK2[analyte].items():
            assert got[pair] == pytest.approx(want, abs=5e-5)

    def test_potassium_rank_two_is_exactly_degenerate(self):
        """The tangent-augmented K+ scaffold carries no label information at all.

        z is linear in a_T, so t'(c) = s_K w_T is independent of c and
        span{t(c), t'(c)} is the same subspace at every anchor. Enlarging a
        scaffold can therefore buy exactly zero label separation.
        """
        assert projective_geometry("K+")["delta_P_rank2"] < 1e-9

    def test_the_other_two_are_not_degenerate_at_rank_two(self):
        for analyte in ("Ca2+", "Mg2+"):
            assert projective_geometry(analyte)["delta_P_rank2"] > 1e-3

    def test_rank_one_separation_is_small_for_every_analyte(self):
        """All three scaffolds are close to a single line, so Pi separates labels weakly."""
        for analyte in PROJECTIVE_D_P:
            assert max(projective_geometry(analyte)["d_P"].values()) < 0.08

    @pytest.mark.parametrize("analyte", list(PROJECTIVE_D_P))
    def test_extreme_pair_is_the_widest(self, analyte):
        d = projective_geometry(analyte)["d_P"]
        assert d["H,Hy"] > d["H,N"] and d["H,Hy"] > d["N,Hy"]

    @pytest.mark.parametrize("analyte", list(PROJECTIVE_D_P))
    def test_degeneracy_bound_holds(self, analyte):
        """|sqrt(Pi(x, y1)) - sqrt(Pi(x, y2))| <= d_P, eq:degeneracy."""
        rng = np.random.default_rng(0)
        pg = projective_geometry(analyte)
        anchors = pg["anchors"]
        t_h = scaffold_at(analyte, anchors["Hypo"])
        t_hy = scaffold_at(analyte, anchors["Hyper"])
        for _ in range(20):
            x = rng.standard_normal(len(t_h))
            pi_1 = (x @ t_h) ** 2 / ((x @ x) * (t_h @ t_h))
            pi_2 = (x @ t_hy) ** 2 / ((x @ x) * (t_hy @ t_hy))
            assert abs(np.sqrt(pi_1) - np.sqrt(pi_2)) <= pg["d_P"]["H,Hy"] + 1e-12


class TestDirectionChange:
    """The scaffold-perturbation table: 1 - cos^2 under a fixed parameter error."""

    def test_matches_appendix_b(self):
        got = direction_change()
        want = {"T amplitude a_T +-15%": 0.00093, "QT phase theta_T +-10%": 0.00373,
                "T width b_T +-15%": 0.00581, "QT phase theta_T +-20%": 0.01404}
        for name, value in want.items():
            assert got[name]["mean"] == pytest.approx(value, abs=5e-6)

    def test_larger_phase_error_moves_the_scaffold_further(self):
        got = direction_change()
        assert got["QT phase theta_T +-20%"]["mean"] > got["QT phase theta_T +-10%"]["mean"]
