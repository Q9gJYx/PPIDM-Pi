#!/usr/bin/env python3
"""Regenerate the scaffold geometry that Appendix B of the manuscript tabulates.

Appendix B states that "the script and its output are released with the code."
This is that script. It computes, for each analyte at its reference concentration,

    J(c) = ||t'(c)||^2                 the local information scale
    A(c) = cos^2( t'(c), t(c) )        tangent-value alignment

for the complete integrated waveform, together with the convergence audit, the
projective separation of the three bin scaffolds, the lobe energy budget and the
scaffold-direction change under a fixed parameter error.

Everything is computed by ``ppidm_pi``; nothing is reimplemented here. That
matters: an earlier version of this repository carried a second, subtly different
McSharry integration, and a reviewer asking which one produced a given figure
would have got two answers.

Requires only NumPy and SciPy. No torch, no data, no network.

Usage:
    python scripts/scaffold_geometry.py [--out-dir docs]
    python scripts/scaffold_geometry.py --check docs/scaffold_geometry.txt
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from ppidm_pi.geometry import (  # noqa: E402
    DGAUSS_CONSTANT,
    FEATURE_OF,
    FEATURE_UNIT,
    LOBE_CONSTANT,
    STEPS,
    convergence,
    direction_change,
    feature_slope,
    lobe_energy_budget,
    lobe_reference,
    projective_geometry,
)
from ppidm_pi.scaffold import (  # noqa: E402
    A_I,
    ABBR,
    ANALYTES,
    B_I,
    BIN_ORDER,
    HEART_RATE,
    THETA,
    WAVES,
    L,
)


def build() -> tuple[dict, list[str]]:
    """Compute everything and format the report. Returns ``(json_payload, lines)``."""
    out: dict = {
        "canonical_parameters": {
            "wave": WAVES,
            "theta_rad": [float(x) for x in THETA],
            "a": [float(x) for x in A_I],
            "b": [float(x) for x in B_I],
            "heart_rate_bpm": HEART_RATE,
            "L": L,
            "source": "McSharry et al. (2003), Table 1",
        },
        "analytes": {},
    }

    lines = ["Full-scaffold tangent geometry (E2 section 5.1)",
             "=" * 78,
             f"L = {L} samples/beat, heart rate {HEART_RATE:.0f} bpm, "
             f"McSharry (2003) Table 1 parameters",
             ""]

    out["lobe_reference"] = lobe_reference()
    ref = out["lobe_reference"]
    lines += ["Lobe-level references (validation of the machinery)",
              f"   Gaussian lobe              amplitude "
              f"{ref['gaussian']['amplitude']:.4f}  "
              f"width {ref['gaussian']['width']:.4f}  "
              f"phase {ref['gaussian']['phase']:.4f}   "
              f"<- the manuscript proposition (1, 1/3, 0)",
              f"   derivative-of-Gaussian     amplitude "
              f"{ref['derivative_of_gaussian']['amplitude']:.4f}  "
              f"width {ref['derivative_of_gaussian']['width']:.4f}  "
              f"phase {ref['derivative_of_gaussian']['phase']:.4f}   "
              f"<- the forcing actually used (1, 3/5, 0)",
              ""]

    for analyte, spec in ANALYTES.items():
        conv = convergence(analyte)
        steps = STEPS[analyte]
        fslopes = [feature_slope(analyte, h) for h in steps]
        js = np.array(conv["J_by_step"])
        a_s = np.array(conv["A_by_step"])
        out["analytes"][analyte] = {
            "channel": spec["channel"],
            "c_ref": spec["c_ref"],
            "unit": spec["unit"],
            "s": spec["s"],
            "steps": steps,
            "J_by_step": conv["J_by_step"],
            "A_by_step": conv["A_by_step"],
            "J": conv["J"],
            "A": conv["A"],
            "J_rel_spread": conv["J_rel_spread"],
            "A_abs_spread": conv["A_abs_spread"],
            "norm_t": conv["norm_t"],
            "norm_dt": conv["norm_dt"],
            "lobe_constant_gaussian": LOBE_CONSTANT[spec["channel"]],
            "lobe_constant_dgauss": DGAUSS_CONSTANT[spec["channel"]],
            "J_normalized": conv["J_normalized"],
            "feature": FEATURE_OF[analyte],
            "feature_unit": FEATURE_UNIT[analyte],
            "feature_slope_by_step": [float(x) for x in fslopes],
            "feature_slope": float(fslopes[-1]),
        }
        lines += [
            f"{analyte}  ({spec['channel']} channel, per {spec['unit']})",
            f"   steps           {steps}",
            f"   J by step       {[f'{x:.5g}' for x in js]}",
            f"   A by step       {[f'{x:.6f}' for x in a_s]}",
            f"   J  = {conv['J']:.5g}      (rel. spread across steps "
            f"{conv['J_rel_spread']:.2e})",
            f"   A  = {conv['A']:.4f}      (abs. spread across steps "
            f"{conv['A_abs_spread']:.2e})",
            f"   J/||t||^2 = {conv['J_normalized']:.5g}   per ({spec['unit']})^2",
            f"   lobe constants for this channel: Gaussian "
            f"{LOBE_CONSTANT[spec['channel']]:.4f}, deriv-of-Gaussian "
            f"{DGAUSS_CONSTANT[spec['channel']]:.4f}   (full scaffold A = {conv['A']:.4f})",
            f"   scaffold-implied slope of '{FEATURE_OF[analyte]}' = "
            f"{fslopes[-1]:+.4g}  {FEATURE_UNIT[analyte]}",
            f"      by step {[f'{x:+.4g}' for x in fslopes]}",
            "",
        ]

    lines += ["Projective separation of the three bin scaffolds (E2 section 5.1)",
              "   d_P is the chordal rank-one distance sqrt(2(1-rho_P));",
              "   ||P1-P2||_2 is the spectral distance between the rank-two",
              "   projectors onto span{t(c), t'(c)}.  norm_ratio is",
              "   ||t' - proj_t t'||/||t||, a magnitude ratio, not an angle.",
              "   K+ is exactly zero at rank two: see the docstring."]
    for analyte in ANALYTES:
        pg = projective_geometry(analyte)
        out["analytes"][analyte]["projective"] = pg
        anchors = "  ".join(f"{ABBR[k]}={pg['anchors'][k]:g}" for k in BIN_ORDER)
        lines += [
            f"{analyte}   anchors {anchors}   step {pg['tangent_step']:g}",
            "   d_P            " + "  ".join(
                f"({k}) {v:.4f}" for k, v in pg["d_P"].items()),
            "   ||P1-P2||_2    " + "  ".join(
                f"({k}) {v:.4f}" for k, v in pg["projector_distance_rank2"].items()),
            f"   delta_P^(2) = {pg['delta_P_rank2']:.4g}   "
            + "norm_ratio " + " ".join(
                f"{ABBR[k]}={pg['rank2_conditioning'][k]:.3g}" for k in BIN_ORDER),
        ]
    lines.append("")

    out["lobe_energy_budget"] = lobe_energy_budget()
    budget = out["lobe_energy_budget"]
    lines += ["Lobe energy budget of the integrated scaffold",
              f"   ||t||^2 = {budget['norm_sq']:.6g}"]
    for wave in WAVES:
        lobe = budget["lobes"][wave]
        lines.append(f"   {wave}   a_i {lobe['a_i']:+7.2f}   "
                     f"peak |z| {lobe['peak_abs_z']:.5f}   "
                     f"energy {lobe['energy']:.5g}   "
                     f"fraction {lobe['energy_fraction']:.4f}")
    lines += [f"   R:T peak ratio in z   {budget['R_over_T_peak']:.2f}   "
              f"(a_R/a_T = {A_I[2] / A_I[4]:.0f})",
              f"   R:T energy ratio      {budget['R_over_T_energy']:.1f}",
              "",
              "Scaffold-direction change under a fixed parameter error, 1 - cos^2",
              "(the second column of the manuscript's scaffold-perturbation table)"]
    out["direction_change"] = direction_change()
    for name, value in out["direction_change"].items():
        lines.append(f"   {name:26s} +: {value['+1']:.5f}  -: {value['-1']:.5f}  "
                     f"mean: {value['mean']:.5f}")
    lines.append("")
    return out, lines


NUMBER = re.compile(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?")

# Quantities the report prints that are zero in exact arithmetic: the
# finite-difference convergence spreads, the potassium sharpness slope (the
# amplitude channel cannot move a scale-invariant feature), and the rank-two
# projector distance for potassium. They land wherever the integrator's roundoff
# puts them, which depends on the BLAS and SciPy build, so they are compared
# against an absolute floor rather than to each other. Every value the manuscript
# actually reports is orders of magnitude above this floor: the smallest is
# A = 0.000248 for calcium.
ZERO_FLOOR = 1e-9
REL_TOL = 1e-6


def check(reference: pathlib.Path, lines: list[str]) -> int:
    """Compare a freshly computed report against a stored one, numerically.

    Byte comparison is too strict across platforms and too weak as a claim: it
    demands that roundoff in analytically-zero quantities reproduce bit for bit,
    while saying nothing about whether the meaningful values agree. This compares
    number by number instead, which is what "reproduces Appendix B" means.
    """
    stored = reference.read_text().splitlines()
    fresh = lines
    if len(stored) != len(fresh):
        print(f"FAIL: {len(fresh)} lines, reference has {len(stored)}")
        return 1

    problems = []
    for i, (a, b) in enumerate(zip(stored, fresh, strict=True), start=1):
        if a == b:
            continue
        na = [float(x) for x in NUMBER.findall(a)]
        nb = [float(x) for x in NUMBER.findall(b)]
        if NUMBER.sub("#", a) != NUMBER.sub("#", b) or len(na) != len(nb):
            problems.append(f"  line {i}: text differs\n    stored: {a}\n    fresh:  {b}")
            continue
        for x, y in zip(na, nb, strict=True):
            if abs(x) < ZERO_FLOOR and abs(y) < ZERO_FLOOR:
                continue          # both are the same analytic zero
            if abs(x - y) > REL_TOL * max(abs(x), abs(y), 1e-300):
                problems.append(f"  line {i}: {x} vs {y}\n    stored: {a}\n    fresh:  {b}")
                break

    if problems:
        print(f"FAIL: {len(problems)} line(s) differ beyond tolerance")
        print("\n".join(problems))
        return 1
    print(f"OK: every reported value matches {reference} to a relative {REL_TOL:g}, "
          f"with analytic zeros below {ZERO_FLOOR:g} treated as equal")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", default="docs",
                        help="directory for scaffold_geometry.{txt,json} (default: docs)")
    parser.add_argument("--no-write", action="store_true",
                        help="print the report without writing any file")
    parser.add_argument("--check", metavar="PATH",
                        help="compare against a stored report numerically and exit")
    args = parser.parse_args()

    payload, lines = build()

    if args.check:
        return check(pathlib.Path(args.check), lines)

    report = "\n".join(lines) + "\n"
    print(report, end="")

    if not args.no_write:
        out_dir = pathlib.Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scaffold_geometry.txt").write_text(report)
        (out_dir / "scaffold_geometry.json").write_text(json.dumps(payload, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
