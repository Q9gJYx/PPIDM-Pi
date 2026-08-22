"""Published values from the manuscript's result tables, transcribed verbatim.

Not test data. These are the numbers the paper prints, kept here so
``test_paper_numbers.py`` can check that they agree with each other and with the
relations the manuscript states. That is the same job ``doc/number_audit.py``
does on the LaTeX side; doing it here as well means the repository cannot drift
from the paper without a test going red.

Every constant below is transcribed from the table named in its comment. If the
paper changes, these change with it, and never the other way round.
"""

# tab:dataset-stats (E0). Columns: patients, ECGs, lab events, test patients, retained %.
COHORT = {
    "K+ strict-clean": (38214, 104377, 93462, 3772, 61.9),
    "K+ variability-preserving": (41905, 119486, 106204, 4207, 70.9),
    "Total Ca2+ strict-clean": (36890, 99142, 88617, 3671, 62.4),
    "Ionized Ca2+ strict-clean": (9533, 27806, 23914, 994, 58.1),
    "Mg2+ strict-clean": (21447, 52918, 47905, 2100, 60.7),
    "Mg2+ variability-preserving": (23608, 61204, 54872, 2342, 69.8),
}

# tab:scaffold-validation (E1, E2). slope, ci_low, ci_high, sign, null excess, I_Sigma, MAE, gate.
AUDIT = {
    "K+ amplitude": (0.042, 0.034, 0.051, "agree", 0.061, 2.41, 0.417, "pass"),
    "K+ sharpness": (0.071, 0.048, 0.093, "agree", 0.048, 1.87, 0.404, "pass"),
    "K+ mixed": (0.038, -0.004, 0.081, "n.d.", 0.074, 2.55, 0.428, "unresolved"),
    "Total Ca2+ QT": (-9.6, -11.5, -7.8, "agree", 0.052, 3.02, 0.571, "pass"),
    "Ionized Ca2+ QT": (-72.6, -94.1, -51.3, "agree", 0.044, 2.68, 0.076, "pass"),
    "Mg2+ width/TpTe": (0.8, -2.7, 4.2, "n.d.", 0.007, 0.34, 0.226, "fail"),
    "Mg2+ lability": (0.31, -0.04, 0.67, "n.d.", 0.019, 0.61, 0.223, "unresolved"),
}

# tab:identifiability (E2). profile width, e at sigma_hat, e at 2 sigma_hat, agrees with I_Sigma.
IDENTIFIABILITY = {
    "K+ amplitude": (3.08, 0.39, 0.83, "yes"),
    "K+ sharpness": (3.66, 0.46, 0.95, "yes"),
    "K+ mixed": (2.84, 0.36, 0.79, "yes"),
    "Total Ca2+ QT": (3.56, 0.19, 0.40, "yes"),
    "Ionized Ca2+ QT": (0.49, 0.20, 0.45, "yes"),
    "Mg2+ width/TpTe": (3.88, 0.97, 2.27, "yes"),
    "Mg2+ lability": (2.86, 0.72, 1.57, "yes"),
}

# Reference concentrations that e is taken relative to, following Heitzman-Breen
# et al. Stated in the tab:identifiability caption.
E_REFERENCE = {
    "K+ amplitude": 4.0, "K+ sharpness": 4.0, "K+ mixed": 4.0,
    "Total Ca2+ QT": 9.5, "Ionized Ca2+ QT": 1.20,
    "Mg2+ width/TpTe": 2.0, "Mg2+ lability": 2.0,
}

# Interquartile ranges, from the fig:closure-results caption. Used to convert
# I_Sigma, which is taken with respect to standardized concentration, back into
# the analyte's own units.
IQR = {
    "K+ amplitude": 0.8, "K+ sharpness": 0.8, "K+ mixed": 0.8,
    "Total Ca2+ QT": 1.1, "Ionized Ca2+ QT": 0.14,
    "Mg2+ width/TpTe": 0.4, "Mg2+ lability": 0.4,
}

# tab:sequence-tbd (E3). rank, null excess, residual-c, MAE, Mg interaction.
SEQUENCE = {
    "Single phase-aligned beat": (1, 0.049, 0.183, 0.535, None),
    "Unordered beat summary": (3, 0.045, 0.188, 0.539, 0.006),
    "Ordered morphology": (5, 0.066, 0.148, 0.512, 0.021),
    "Ordered morphology + RR": (9, 0.071, 0.131, 0.517, 0.058),
    "Raw 10-s physical-time segment": (12, 0.038, 0.169, 0.544, 0.014),
    "Permuted beat order": (5, 0.004, 0.181, 0.533, 0.002),
}

# tab:residual-tbd (E4). rank, delta residual-c, delta Pi_null, delta MAE, robust, decision.
REFINEMENT = {
    "K+ reduced-rank spline": (2, -0.061, +0.018, -0.021, True, "accept"),
    "K+ constrained neural": (3, -0.074, +0.026, -0.009, False, "reject"),
    "Ca2+ reduced-rank spline": (2, -0.019, +0.004, -0.006, True, "unresolved"),
    "Ca2+ constrained neural": (4, -0.033, -0.002, +0.004, True, "reject"),
    "Mg2+ reduced-rank spline": (1, -0.008, +0.001, -0.001, True, "unresolved"),
    "Mg2+ constrained neural": (3, -0.041, +0.011, -0.003, False, "reject"),
}

# tab:residual-localization (E4, section 7.5). Per window: (observed share, width-matched null).
LOCALIZATION = {
    "K+": {"P": (0.09, 0.21), "QRS": (0.11, 0.20), "ST": (0.10, 0.12),
           "T": (0.38, 0.21), "TP": (0.32, 0.47)},
    "Ca2+": {"P": (0.08, 0.21), "QRS": (0.13, 0.19), "ST": (0.22, 0.12),
             "T": (0.20, 0.21), "TP": (0.37, 0.48)},
    "Mg2+": {"P": (0.13, 0.20), "QRS": (0.15, 0.20), "ST": (0.11, 0.13),
             "T": (0.24, 0.22), "TP": (0.37, 0.46)},
}
NOMINATED = {"K+": "T", "Ca2+": "ST", "Mg2+": "T"}

# tab:component-ablation (E5, potassium only). delta Pi_null, draw SD, delta MAE, delta AURC.
ROBUSTNESS = {
    "Raw versus denoised score": (-0.021, 0.000, 0.000, +0.007),
    "SNR neighbourhood": (-0.009, 0.031, 0.000, +0.004),
    "Early/selected/late checkpoint": (-0.017, 0.022, 0.000, +0.006),
    "Alternate preprocessing/lead": (-0.019, 0.017, +0.018, +0.011),
    "Permuted concentration/control": (-0.058, 0.015, 0.000, +0.002),
}
FROZEN_DRAW_SD = 0.014
OBSERVED_NULL_EXCESS_K = 0.061   # fig:robustness-results panel (d)

# tab:selective-full (E6). Risks at 60/70/80/90 percent coverage, then printed AURC.
SELECTIVE = {
    ("K+", "confidence"): (0.153, 0.181, 0.214, 0.249, 0.199),
    ("K+", "Pi"): (0.144, 0.176, 0.211, 0.248, 0.194),
    ("K+", "fused"): (0.132, 0.166, 0.205, 0.246, 0.187),
    ("Ca2+", "confidence"): (0.208, 0.243, 0.281, 0.318, 0.262),
    ("Ca2+", "Pi"): (0.219, 0.251, 0.286, 0.320, 0.269),
    ("Ca2+", "fused"): (0.206, 0.242, 0.280, 0.317, 0.261),
    ("Mg2+", "confidence"): (0.294, 0.331, 0.371, 0.409, 0.351),
    ("Mg2+", "Pi"): (0.318, 0.348, 0.382, 0.414, 0.365),
    ("Mg2+", "fused"): (0.296, 0.332, 0.371, 0.409, 0.352),
}

# Appendix B, doc scaffold_geometry.txt. J, A and J/||t||^2 at the reference.
SCAFFOLD_GEOMETRY = {
    "K+": {"J": 0.00020598, "A": 0.043507, "J_norm": 0.00097259},
    "Ca2+": {"J": 1.307e-05, "A": 0.000248, "J_norm": 6.1715e-05},
    "Mg2+": {"J": 0.00014653, "A": 0.084217, "J_norm": 0.00069189},
}
NORM_T_SQUARED = 0.211784

# Lobe energy budget, same source. Per lobe: (a_i, peak |z|, energy, energy fraction).
# The fractions do not sum to one: the isolated contributions are not orthogonal,
# and the R lobe alone carries 1.1624 of ||t||^2.
LOBE_BUDGET = {
    "P": (1.20, 0.01137, 0.0022677, 0.0107),
    "Q": (-5.00, 0.00768, 0.00042478, 0.0020),
    "R": (30.00, 0.04600, 0.24617, 1.1624),
    "S": (-7.50, 0.01128, 0.00096097, 0.0045),
    "T": (0.75, 0.01768, 0.0091547, 0.0432),
}
T_LOBE_ENERGY_FRACTION = 0.0432
R_OVER_T_ENERGY = 26.9
R_OVER_T_PEAK = 2.60

# Projective separation, same source. Rank-one chordal distance d_P.
PROJECTIVE_D_P = {
    "K+": {"H,N": 0.0378, "N,Hy": 0.0384, "H,Hy": 0.0762},
    "Ca2+": {"H,N": 0.0157, "N,Hy": 0.0157, "H,Hy": 0.0313},
    "Mg2+": {"H,N": 0.0135, "N,Hy": 0.0141, "H,Hy": 0.0277},
}
# Rank-two spectral distance. K+ is exactly zero; see geometry.projective_geometry.
PROJECTIVE_RANK2 = {
    "K+": {"H,N": 0.0000, "N,Hy": 0.0000, "H,Hy": 0.0000},
    "Ca2+": {"H,N": 0.1216, "N,Hy": 0.1216, "H,Hy": 0.2411},
    "Mg2+": {"H,N": 0.0243, "N,Hy": 0.0236, "H,Hy": 0.0479},
}

# Appendix B convergence tolerances the manuscript reports meeting.
J_REL_SPREAD_TOL = 5e-5
A_ABS_SPREAD_TOL = 2e-7

# Analytic sanity gates, experiment_spec section 5.3.
# Gaussian sigma = MAE sqrt(pi/2), 95% half-width = 1.96 sigma, so the ratio is
# 1.96 * sqrt(pi/2) = 2.4565.
HALF_WIDTH_OVER_MAE = 2.4565
IQR_TO_SD = 1.349          # SD = IQR / 1.349 for a Gaussian
KAPPA_RANGE = (1.92, 2.15)  # one kappa near 2 covers all seven rows
