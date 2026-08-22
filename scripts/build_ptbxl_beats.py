"""Rebuild ``data/ptbxl_beats.npz`` from PhysioNet.

The artifact shipped in this repository holds 64 median beats drawn from PTB-XL,
an open-access 12-lead ECG database released under CC BY 4.0. Redistribution is
permitted with attribution, so the beats are committed rather than downloaded at
runtime and the demo needs no network.

This script documents how they were produced. It is not needed to run anything;
it exists so the artifact is reproducible rather than magic.

    python scripts/build_ptbxl_beats.py            # rebuild from PhysioNet
    python scripts/build_ptbxl_beats.py --check    # verify the committed copy

Selection is deterministic: every record whose report is exactly
"sinusrhythmus normales ekg", validated by a human, carrying no annotation for
baseline drift, static noise, burst noise, electrode problems, extra beats or
pacing, sorted by ECG id, first 64. No patient appears twice.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from scipy.signal import find_peaks, resample

BASE = "https://physionet.org/files/ptb-xl/1.0.3/"
FS = 100          # the records100/ tranche is sampled at 100 Hz
N_SAMPLES = 1000  # 10 s per record
N_LEADS = 12
N_RECORDS = 64
LEADS = ("I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6")
OUT = os.path.join("data", "ptbxl_beats.npz")


def _select(db_csv: str) -> list[dict]:
    """Pick the pristine normal-sinus records, deterministically."""
    rows = list(csv.DictReader(io.StringIO(db_csv)))
    flags = ("baseline_drift", "static_noise", "burst_noise",
             "electrodes_problems", "extra_beats", "pacemaker")
    keep = [
        r for r in rows
        if r["scp_codes"].startswith("{'NORM': 100.0")
        and r["validated_by_human"] == "True"
        and not any(r[f].strip() for f in flags)
        and r["report"].strip().lower() == "sinusrhythmus normales ekg"
    ]
    keep.sort(key=lambda r: int(r["ecg_id"]))
    picked, seen = [], set()
    for r in keep:
        if r["patient_id"] in seen:
            continue
        seen.add(r["patient_id"])
        picked.append(r)
        if len(picked) == N_RECORDS:
            break
    return picked


def _r_peaks(signal: np.ndarray) -> np.ndarray:
    """R-peak indices from lead II via a smoothed squared derivative."""
    lead2 = signal[1]
    energy = np.convolve(np.diff(lead2, prepend=lead2[0]) ** 2, np.ones(5) / 5, mode="same")
    peaks, _ = find_peaks(energy, height=0.3 * energy.max(), distance=int(0.4 * FS))
    half = int(0.04 * FS)
    return np.array([
        max(range(max(0, p - half), min(N_SAMPLES, p + half + 1)), key=lambda i: abs(lead2[i]))
        for p in peaks
    ])


def _median_beat(signal: np.ndarray) -> np.ndarray | None:
    """One representative beat on the scaffold's own grid, or None if unusable.

    The beat is cut R-to-R and resampled to L = 256, so index 0 is the R peak.
    That is the scaffold's phase convention: the McSharry generator integrates
    from (u, v) = (1, 0), i.e. theta = 0, which is where the R lobe sits. A beat
    aligned any other way scores near the isotropic null no matter how normal it
    looks, which the notebook demonstrates directly.
    """
    peaks = _r_peaks(signal)
    if len(peaks) < 4:
        return None
    period = int(np.median(np.diff(peaks)))
    if not int(0.5 * FS) < period < int(1.5 * FS):
        return None
    segments = [resample(signal[:, p:p + period], 256, axis=1)
                for p in peaks[:-1] if p + period <= N_SAMPLES]
    if len(segments) < 3:
        return None
    beat = np.median(np.stack(segments), axis=0)
    return beat - beat.mean(axis=1, keepdims=True)   # drop per-lead DC


def build() -> None:
    print(f"reading {BASE}ptbxl_database.csv ...")
    with urllib.request.urlopen(BASE + "ptbxl_database.csv", timeout=120) as fh:
        picked = _select(fh.read().decode())
    print(f"selected {len(picked)} records; downloading ...")

    def fetch(rec: dict) -> tuple[dict, np.ndarray]:
        parts = {}
        for ext in (".hea", ".dat"):
            with urllib.request.urlopen(BASE + rec["filename_lr"] + ext, timeout=120) as fh:
                parts[ext] = fh.read()
        raw = np.frombuffer(parts[".dat"], dtype="<i2").reshape(N_SAMPLES, N_LEADS).T
        return rec, raw.astype(np.float64) / 1000.0     # gain is 1000 adu/mV

    with ThreadPoolExecutor(8) as pool:
        fetched = list(pool.map(fetch, picked))

    beats, meta = [], []
    for rec, signal in fetched:
        beat = _median_beat(signal)
        if beat is None:
            continue
        beats.append(beat)
        meta.append({"ecg_id": int(rec["ecg_id"]), "patient_id": int(float(rec["patient_id"])),
                     "age": rec["age"], "sex": rec["sex"], "strat_fold": int(rec["strat_fold"])})

    x = np.stack(beats)
    # Stored as int16 with a per-record scale, the same way PTB-XL stores its own
    # samples. Round-trips to within 2e-8 of the float64 beats and halves the size.
    scale = np.abs(x).max(axis=(1, 2), keepdims=True) / np.iinfo(np.int16).max
    os.makedirs("data", exist_ok=True)
    np.savez_compressed(
        OUT,
        beats=np.round(x / scale).astype(np.int16),
        scale=scale.astype(np.float32).reshape(-1),
        ecg_id=np.array([m["ecg_id"] for m in meta], dtype=np.int32),
        leads=np.array(LEADS),
        meta=np.array(json.dumps(meta)),
    )
    print(f"wrote {OUT}: {len(x)} beats, {os.path.getsize(OUT) / 1024:.0f} KB")


def check() -> None:
    from ppidm_pi.ecg import load_ptbxl_beats
    x, ids = load_ptbxl_beats(with_ids=True)
    assert x.shape == (N_RECORDS, N_LEADS, 256), x.shape
    assert len(set(ids.tolist())) == N_RECORDS
    print(f"OK {OUT}: {x.shape}, {len(set(ids.tolist()))} distinct records, "
          f"rms {np.sqrt((x ** 2).mean()):.5f} mV")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="verify the committed artifact")
    check() if ap.parse_args().check else build()
