"""The shipped PTB-XL beats, and what the scaffold does on data it did not generate.

Every other test in this suite feeds the scaffold its own output, so alignment is
guaranteed by construction. These tests are the only ones where the scaffold can
actually be wrong.
"""

import numpy as np
import pytest
import torch

from ppidm_pi.ecg import LEADS, load_ptbxl_beats, ptbxl_metadata
from ppidm_pi.plausibility import (
    as_scaffold,
    isotropic_null,
    plausibility_index,
    plausibility_per_lead,
)
from ppidm_pi.scaffold import L, canonical_waveform

N_BEATS = 64


@pytest.fixture(scope="module")
def beats():
    return load_ptbxl_beats()


@pytest.fixture(scope="module")
def scaffold():
    # The beats are DC-removed per lead, so the scaffold must be too; Pi is
    # invariant to scale but not to an offset.
    t = as_scaffold(canonical_waveform())
    return t - t.mean()


# --- the artifact itself ----------------------------------------------------

def test_shape_and_dtype(beats):
    assert beats.shape == (N_BEATS, len(LEADS), L)
    assert beats.dtype == np.float64
    assert np.isfinite(beats).all()


def test_one_beat_per_patient():
    meta = ptbxl_metadata()
    assert len(meta) == N_BEATS
    assert len({m["patient_id"] for m in meta}) == N_BEATS
    assert len({m["ecg_id"] for m in meta}) == N_BEATS


def test_leads_are_dc_removed(beats):
    # Preprocessing subtracts the per-lead mean. int16 quantization leaves a
    # residue of order one quantum, far below the millivolt scale of the signal.
    assert np.abs(beats.mean(axis=-1)).max() < 1e-4


def test_amplitudes_are_physiological(beats):
    # Millivolts. A normal 12-lead beat sits well inside +-5 mV, and a lead that
    # were all zeros would signal a preprocessing failure.
    peak = np.abs(beats).max(axis=-1)
    assert peak.max() < 5.0
    assert peak.min() > 1e-3


# --- what the scaffold does on real hearts ----------------------------------

def test_scaffold_beats_the_isotropic_null_on_real_ecgs(beats, scaffold):
    """The claim the synthetic cohort cannot make.

    Rank one at L = 256 gives a null of 1/256 = 0.0039. The observed mean is
    about 0.147 with a standard error near 0.007, so the margin is roughly
    twenty standard errors; 0.05 is a floor far below that, chosen so the test
    fails on a broken scaffold rather than on sampling noise.
    """
    pi = plausibility_index(torch.from_numpy(beats), scaffold)
    assert pi.mean().item() > 0.05 > isotropic_null(1, L)


def test_alignment_is_load_bearing(beats, scaffold):
    """Index 0 must be the R peak, because that is where the generator starts.

    A quarter-beat phase error drops Pi by an order of magnitude, back toward the
    null. This is what makes the R-locked resampling in the build script part of
    the contract rather than a convenience.
    """
    x = torch.from_numpy(beats)
    aligned = plausibility_index(x, scaffold).mean().item()
    quarter = plausibility_index(torch.roll(x, L // 4, dims=-1), scaffold).mean().item()
    assert quarter < aligned / 3.0


def test_pi_is_maximized_at_zero_phase_error(beats, scaffold):
    x = torch.from_numpy(beats)
    shifts = range(0, L, 8)
    curve = [plausibility_index(torch.roll(x, s, dims=-1), scaffold).mean().item() for s in shifts]
    assert int(np.argmax(curve)) == 0


def test_frontal_leads_outrank_the_worst_precordial_lead(beats, scaffold):
    """A single rotating dipole is a frontal-plane model.

    McSharry's generator produces one scalar trajectory, so it describes the
    limb leads better than the precordial ones, which sit close enough to the
    heart to see local rather than summed activity. V2 is the extreme case.
    """
    per_lead = plausibility_per_lead(torch.from_numpy(beats), scaffold).mean(0)
    by_name = dict(zip(LEADS, per_lead.tolist(), strict=True))
    assert by_name["II"] > by_name["V2"]
    assert min(by_name[n] for n in ("I", "II", "III")) > by_name["V2"]


def test_every_lead_clears_the_null(beats, scaffold):
    per_lead = plausibility_per_lead(torch.from_numpy(beats), scaffold).mean(0)
    assert (per_lead > 5 * isotropic_null(1, L)).all()
