"""EEG data sources: real PhysioNet EEGBCI recordings, a synthetic fallback, and
ground-truth seizure injection for evaluating anomaly detection."""
from __future__ import annotations

import numpy as np
import mne

import os
from pathlib import Path

from .config import CHANNELS

# raw EDFs go to the standard MNE folder (short path; avoids Windows MAX_PATH issues)
RAW_DIR = Path(os.environ.get("NEUROSYNC_RAW", Path.home() / "mne_data"))

mne.set_log_level("ERROR")


def load_eegbci(subject: int, runs=(1, 2, 3)) -> mne.io.BaseRaw:
    """Download (once) and load PhysioNet EEG Motor Movement/Imagery recordings.
    Runs 1/2 = eyes-open/eyes-closed baseline, 3 = motor task."""
    from mne.datasets import eegbci
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    files = eegbci.load_data(subject, list(runs), path=str(RAW_DIR), update_path=False, verbose=False)
    raws = [mne.io.read_raw_edf(f, preload=True, verbose=False) for f in files]
    raw = mne.concatenate_raws(raws)
    eegbci.standardize(raw)
    raw.pick(CHANNELS)
    raw.set_montage("standard_1020")
    raw.info["subject_info"] = {"his_id": f"S{subject:03d}"}
    return raw


def synthetic_raw(seed: int = 0, seconds: float = 240.0, sfreq: float = 160.0) -> mne.io.RawArray:
    """Offline fallback: network of coupled noisy oscillators with a posterior alpha
    rhythm, frontal theta and 1/f background, mixed by a distance-based coupling matrix."""
    rng = np.random.default_rng(seed)
    n = len(CHANNELS)
    t = np.arange(int(seconds * sfreq)) / sfreq
    pos = electrode_positions()
    d = np.linalg.norm(pos[:, None] - pos[None], axis=-1)
    mix = np.exp(-d / 0.35)
    mix /= mix.sum(1, keepdims=True)
    src = np.cumsum(rng.standard_normal((n, t.size)), axis=1)
    src = mne.filter.filter_data(src, sfreq, 1, 45, verbose=False)
    post = np.array([c[0] in "PO" for c in CHANNELS], float)
    front = np.array([c[0] == "F" for c in CHANNELS], float)
    alpha_f = 10 + rng.normal(0, 0.5)
    for i in range(n):
        amp = (1 + 0.5 * np.sin(2 * np.pi * 0.05 * t + rng.uniform(0, 6)))
        src[i] += 3 * post[i] * amp * np.sin(2 * np.pi * alpha_f * t + rng.uniform(0, 6))
        src[i] += 1.5 * front[i] * np.sin(2 * np.pi * 6 * t + rng.uniform(0, 6))
    data = mix @ src * 1e-6 * 10
    raw = mne.io.RawArray(data, mne.create_info(CHANNELS, sfreq, "eeg"))
    raw.set_montage("standard_1020")
    return raw


def electrode_positions() -> np.ndarray:
    """3D head-frame positions (metres) of the 19 electrodes from the standard 10-20 montage."""
    mont = mne.channels.make_standard_montage("standard_1020")
    p = mont.get_positions()["ch_pos"]
    return np.array([p[c] for c in CHANNELS])


def inject_seizure(data: np.ndarray, sfreq: float, onset: float, duration: float,
                   focus: list[int], rng: np.random.Generator, spread_speed: float = 0.04,
                   amp: float = 2.5):
    """Inject a focal-onset seizure: rhythmic ~3 Hz spike-and-wave that starts at `focus`
    electrodes and propagates to neighbours (by scalp distance), with rising amplitude and
    synchrony. Returns modified data and a per-sample boolean label vector."""
    out = data.copy()
    n, ns = data.shape
    pos = electrode_positions()
    dist = np.min(np.linalg.norm(pos[:, None] - pos[focus][None], axis=-1), axis=1)
    t0, t1 = int(onset * sfreq), int((onset + duration) * sfreq)
    tt = np.arange(t1 - t0) / sfreq
    f0 = rng.uniform(2.5, 4.0)
    chirp = 2 * np.pi * np.cumsum(f0 * (1 - 0.25 * tt / duration)) / sfreq   # slows down over time
    spike = np.sign(np.sin(chirp)) * np.abs(np.sin(chirp)) ** 6                # sharp spike
    wave = -0.6 * np.sin(chirp - 0.8)                                          # slow wave
    pattern = spike + wave
    scale = data.std(axis=1)
    for ch in range(n):
        delay = dist[ch] / spread_speed                     # seconds until seizure reaches channel
        if delay > duration * 0.8:
            continue
        env = np.clip((tt - delay) / 3.0, 0, 1) * np.clip((duration - tt) / 2.0, 0, 1)
        gain = amp * np.exp(-dist[ch] / 0.08)
        out[ch, t0:t1] += gain * scale[ch] * env * np.roll(pattern, int(delay * 5))
    labels = np.zeros(ns, bool)
    labels[t0:t1] = True
    return out, labels
