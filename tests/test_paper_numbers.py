"""The manuscript's tables must agree with each other and with its stated relations.

This mirrors the numeric half of ``doc/number_audit.py`` on the paper side. Every
check here is a relation the manuscript asserts in prose or in a caption, applied
to the numbers it prints. Nothing is recomputed from data; the point is internal
consistency, which is what a reader can verify without credentialed access.
"""

import math

import pytest
from paper_tables import (
    AUDIT,
    COHORT,
    E_REFERENCE,
    HALF_WIDTH_OVER_MAE,
    IDENTIFIABILITY,
    IQR,
    IQR_TO_SD,
    KAPPA_RANGE,
    LOCALIZATION,
    NOMINATED,
    REFINEMENT,
    SELECTIVE,
    SEQUENCE,
)

from ppidm_pi.selective import COVERAGE_GRID, aurc


class TestSelectiveTable:
    """tab:selective-full: AURC is recomputable from the four risks beside it."""

    @pytest.mark.parametrize("key", list(SELECTIVE))
    def test_aurc_matches_printed(self, key):
        *risks, printed = SELECTIVE[key]
        assert aurc(risks) == pytest.approx(printed, abs=5e-4)

    @pytest.mark.parametrize("key", list(SELECTIVE))
    def test_risk_rises_with_coverage(self, key):
        """Risk rises monotonically on the reported coverage grid."""
        risks = SELECTIVE[key][:4]
        assert list(risks) == sorted(risks)

    @pytest.mark.parametrize("key", list(SELECTIVE))
    def test_below_chance(self, key):
        """Macro-averaging over three bins puts chance at 2/3; every row beats it."""
        assert max(SELECTIVE[key][:4]) < 2.0 / 3.0

    def test_fusion_helps_potassium(self):
        """The headline selective claim: fusing Pi with confidence lowers K+ AURC."""
        assert SELECTIVE[("K+", "fused")][4] < SELECTIVE[("K+", "confidence")][4]

    def test_pi_alone_is_worse_for_magnesium(self):
        """No general selective advantage is claimed, and magnesium is the counterexample."""
        assert SELECTIVE[("Mg2+", "Pi")][4] > SELECTIVE[("Mg2+", "confidence")][4]

    def test_grid_is_the_prespecified_one(self):
        assert COVERAGE_GRID == (0.6, 0.7, 0.8, 0.9)


class TestIdentifiabilityArithmetic:
    """tab:identifiability: every e is recomputable from the width beside it."""

    @pytest.mark.parametrize("row", list(IDENTIFIABILITY))
    def test_e_from_width(self, row):
        """e = (width / 2) / c_ref, so each e follows from the profile width.

        The table prints e to two decimals, so agreement to half a unit in the
        last place is the tightest claim the printed precision supports. Three
        rows sit exactly on that boundary (K+ amplitude 0.3850 against 0.39,
        K+ mixed 0.3550 against 0.36, Mg2+ lability 0.7150 against 0.72), hence
        the slack past 0.005 rather than a bare 0.005.
        """
        width, e_sigma, _, _ = IDENTIFIABILITY[row]
        assert width / 2.0 / E_REFERENCE[row] == pytest.approx(e_sigma, abs=5.1e-3)

    @pytest.mark.parametrize("row", list(IDENTIFIABILITY))
    def test_profiles_flatten(self, row):
        """e at 2 sigma exceeds e at sigma by more than a factor of two."""
        _, e_sigma, e_two_sigma, _ = IDENTIFIABILITY[row]
        assert e_two_sigma / e_sigma > 2.0

    @pytest.mark.parametrize("row", list(IDENTIFIABILITY))
    def test_half_width_exceeds_gaussian_floor(self, row):
        """half-width >= 2.4565 MAE, the Gaussian floor of experiment_spec 5.3."""
        half_width = IDENTIFIABILITY[row][0] / 2.0
        mae = AUDIT[row][6]
        assert half_width >= HALF_WIDTH_OVER_MAE * mae

    @pytest.mark.parametrize("row", list(IDENTIFIABILITY))
    def test_half_width_exceeds_local_bound(self, row):
        """half-width >= 1.96 / sqrt(I_Sigma), in the analyte's own spread."""
        half_width = IDENTIFIABILITY[row][0] / 2.0
        i_sigma = AUDIT[row][5]
        sd = IQR[row] / IQR_TO_SD
        assert half_width >= 1.96 * sd / math.sqrt(i_sigma)

    def test_single_kappa_covers_every_row(self):
        """half-width = kappa 1.96 SD / sqrt(I_Sigma), with one kappa near 2 for all seven.

        The manuscript quotes the range to two decimals, so the endpoints are
        checked with half-a-last-place slack: the computed spread is
        [1.9217, 2.1530], which rounds to exactly [1.92, 2.15].
        """
        kappas = []
        for row, (width, *_rest) in IDENTIFIABILITY.items():
            sd = IQR[row] / IQR_TO_SD
            kappas.append((width / 2.0) * math.sqrt(AUDIT[row][5]) / (1.96 * sd))
        lo, hi = KAPPA_RANGE
        assert lo - 0.005 <= min(kappas) and max(kappas) <= hi + 0.005, kappas
        # "one kappa near 2 covering all seven rows": the spread is narrow.
        assert max(kappas) / min(kappas) < 1.13

    def test_agreement_column_is_uniformly_yes(self):
        """Disagreement would be the informative case, and none appears."""
        assert all(row[3] == "yes" for row in IDENTIFIABILITY.values())


class TestAuditGates:
    """tab:scaffold-validation: each gate is a deterministic function of its columns."""

    @pytest.mark.parametrize("row", list(AUDIT))
    def test_sign_column_tracks_the_interval(self, row):
        """Sign reads agree exactly when the interval excludes zero."""
        _slope, lo, hi, sign, *_ = AUDIT[row]
        excludes_zero = (lo > 0 and hi > 0) or (lo < 0 and hi < 0)
        assert (sign == "agree") == excludes_zero

    @pytest.mark.parametrize("row", list(AUDIT))
    def test_gate_follows_from_sign_and_null(self, row):
        """pass when resolved; otherwise unresolved if it still beats its null, else fail."""
        _slope, _lo, _hi, sign, null_excess, _i_sigma, _mae, gate = AUDIT[row]
        if sign == "agree":
            expected = "pass"
        else:
            expected = "unresolved" if null_excess > 0.01 else "fail"
        assert gate == expected

    def test_four_of_seven_pass(self):
        """The abstract's headline count."""
        assert sum(r[7] == "pass" for r in AUDIT.values()) == 4
        assert len(AUDIT) == 7

    def test_only_magnesium_width_fails(self):
        assert [k for k, v in AUDIT.items() if v[7] == "fail"] == ["Mg2+ width/TpTe"]


class TestRefinement:
    """tab:residual-tbd: one update accepted, and the decision rule is mechanical."""

    @pytest.mark.parametrize("row", list(REFINEMENT))
    def test_decision_follows_from_gate_columns(self, row):
        """Accept needs all four columns moving the right way together."""
        _rank, d_resid, d_pi, d_mae, robust, decision = REFINEMENT[row]
        all_good = d_resid < 0 and d_pi > 0 and d_mae < 0 and robust
        if not robust or d_pi <= 0 or d_mae >= 0:
            assert decision == "reject"
        elif all_good and abs(d_mae) >= 0.01:
            assert decision == "accept"
        else:
            assert decision == "unresolved"

    def test_exactly_one_accepted(self):
        accepted = [k for k, v in REFINEMENT.items() if v[5] == "accept"]
        assert accepted == ["K+ reduced-rank spline"]

    def test_accepted_update_matches_the_abstract(self):
        """MAE 0.417 to 0.396 mEq/L, a 5.0% relative reduction."""
        before = AUDIT["K+ amplitude"][6]
        delta = REFINEMENT["K+ reduced-rank spline"][3]
        after = before + delta
        assert after == pytest.approx(0.396, abs=5e-4)
        assert (before - after) / before == pytest.approx(0.050, abs=5e-4)


class TestLocalization:
    """tab:residual-localization: shares partition the beat, nulls do not."""

    @pytest.mark.parametrize("analyte", list(LOCALIZATION))
    def test_shares_sum_to_one(self, analyte):
        total = sum(v[0] for v in LOCALIZATION[analyte].values())
        assert total == pytest.approx(1.0, abs=5e-3)

    @pytest.mark.parametrize("analyte", list(LOCALIZATION))
    def test_nulls_do_not_sum_to_one(self, analyte):
        """Each null is a per-window upper quantile, not a share."""
        total = sum(v[1] for v in LOCALIZATION[analyte].values())
        assert total > 1.05

    @pytest.mark.parametrize("analyte", list(LOCALIZATION))
    def test_nomination_is_the_largest_margin_over_null(self, analyte):
        margins = {w: obs - null for w, (obs, null) in LOCALIZATION[analyte].items()}
        best = max(margins, key=margins.get)
        assert best == NOMINATED[analyte]
        assert margins[best] > 0

    def test_nomination_margins_rank_k_then_ca_then_mg(self):
        """Margins rank K (0.17) > Ca (0.10) > Mg (0.02)."""
        margins = {}
        for analyte, windows in LOCALIZATION.items():
            obs, null = windows[NOMINATED[analyte]]
            margins[analyte] = round(obs - null, 2)
        assert margins == {"K+": 0.17, "Ca2+": 0.10, "Mg2+": 0.02}
        assert margins["K+"] > margins["Ca2+"] > margins["Mg2+"]


class TestCohortAndSequence:
    """tab:dataset-stats nesting, and the E3 negative control."""

    @pytest.mark.parametrize("analyte", ["K+", "Mg2+"])
    def test_variability_preserving_contains_strict_clean(self, analyte):
        strict = COHORT[f"{analyte} strict-clean"]
        loose = COHORT[f"{analyte} variability-preserving"]
        assert all(b > a for a, b in zip(strict[:4], loose[:4], strict=True))
        assert loose[4] > strict[4]

    def test_ionized_calcium_nested_in_total(self):
        assert all(a < b for a, b in
                   zip(COHORT["Ionized Ca2+ strict-clean"][:4],
                       COHORT["Total Ca2+ strict-clean"][:4], strict=True))

    @pytest.mark.parametrize("cohort", list(COHORT))
    def test_test_split_is_about_a_tenth_of_patients(self, cohort):
        patients, _ecgs, _labs, test_patients, _retained = COHORT[cohort]
        assert 0.09 <= test_patients / patients <= 0.11

    @pytest.mark.parametrize("cohort", list(COHORT))
    def test_lab_events_below_ecg_count(self, cohort):
        """One measurement can be the closest match for two ECGs in the same window."""
        _patients, ecgs, labs, _test, _retained = COHORT[cohort]
        assert labs < ecgs

    def test_permuted_beat_order_sits_at_its_null(self):
        """The prespecified E3 negative control, matched in rank to ordered morphology."""
        control = SEQUENCE["Permuted beat order"]
        ordered = SEQUENCE["Ordered morphology"]
        assert control[0] == ordered[0]          # matched rank
        assert control[1] < 0.01                 # null excess at the isotropic floor
        assert ordered[1] > 6 * control[1]

    def test_rr_representation_carries_the_magnesium_increment(self):
        assert SEQUENCE["Ordered morphology + RR"][4] == max(
            v[4] for v in SEQUENCE.values() if v[4] is not None)
