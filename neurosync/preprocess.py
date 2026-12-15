"""Signal processing: filtering, ICA artifact removal, windowing and spectral features."""
from __future__ import annotations

import numpy as np
import mne
from scipy.signal import welch

from .config import BANDS, PipelineConfig


def clean(raw: mne.io.BaseRaw, cfg: PipelineConfig = PipelineConfig(), use_ica: bool = True):
    """Notch + band-pass + common-average reference + ICA ocular-artifact removal.
    Fp1/Fp2 act as EOG proxies (no dedicated EOG channel in 10-20 clinical caps)."""
    raw = raw.copy().load_data()
    if raw.info["sfreq"] != cfg.sfreq:
        raw.resample(cfg.sfreq)
    raw.notch_filter(cfg.notch, verbose=False)
    raw.filter(cfg.l_freq, cfg.h_freq, verbose=False)
    raw.set_eeg_reference("average", verbose=False)
    report = {"ica_excluded": [], "ica_used": False}
    if use_ica:
        ica = mne.preprocessing.ICA(n_components=cfg.ica_components, random_state=0,
                                    max_iter="auto", method="fastica")
        ica.fit(raw.copy().filter(1.0, None, verbose=False), verbose=False)
        bad, _ = ica.find_bads_eog(raw, ch_name=["Fp1", "Fp2"], threshold=3.0, verbose=False)
        bad = bad[:2]  # never remove more than 2 components: protects neural signal
        ica.exclude = bad
        ica.apply(raw, verbose=False)
        report = {"ica_excluded": [int(b) for b in bad], "ica_used": True}
    return raw, report


def window_starts(n_samples: int, cfg: PipelineConfig) -> np.ndarray:
    w, s = int(cfg.win_sec * cfg.sfreq), int(cfg.step_sec * cfg.sfreq)
    return np.arange(0, n_samples - w + 1, s)


def spectral_features(data: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Per window & channel: 5 log band powers (Welch), Hjorth mobility, Hjorth complexity,
    log line-length. Returns (W, C, 8)."""
    w = int(cfg.win_sec * cfg.sfreq)
    starts = window_starts(data.shape[1], cfg)
    segs = np.stack([data[:, s:s + w] for s in starts])            # (W, C, w)
    f, pxx = welch(segs, fs=cfg.sfreq, nperseg=min(w, 128), axis=-1)
    bp = []
    for lo, hi in BANDS.values():
        m = (f >= lo) & (f < hi)
        bp.append(np.log(np.trapezoid(pxx[..., m], f[m], axis=-1) + 1e-20))
    d1 = np.diff(segs, axis=-1)
    d2 = np.diff(d1, axis=-1)
    v0, v1, v2 = segs.var(-1) + 1e-20, d1.var(-1) + 1e-20, d2.var(-1) + 1e-20
    mob = np.sqrt(v1 / v0)
    comp = np.sqrt(v2 / v1) / mob
    ll = np.log(np.abs(d1).sum(-1) + 1e-20)
    return np.stack(bp + [mob, comp, ll], axis=-1).astype(np.float32)


def window_labels(labels: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    w = int(cfg.win_sec * cfg.sfreq)
    return np.array([labels[s:s + w].mean() for s in window_starts(labels.size, cfg)], np.float32)
