"""Dynamic functional connectivity graphs (phase-locking value) and graph-theory metrics."""
from __future__ import annotations

import numpy as np
import mne
from scipy.signal import hilbert
from scipy.sparse.csgraph import shortest_path

from .config import BANDS, PLV_BANDS, PipelineConfig
from .preprocess import window_starts


def dynamic_plv(data: np.ndarray, cfg: PipelineConfig) -> np.ndarray:
    """Band-wise phase-locking value for every sliding window.
    Returns (W, B, C, C) with B = len(PLV_BANDS). Fully vectorised via a complex Gram matrix."""
    w = int(cfg.win_sec * cfg.sfreq)
    starts = window_starts(data.shape[1], cfg)
    out = np.empty((len(starts), len(PLV_BANDS), data.shape[0], data.shape[0]), np.float32)
    for b, name in enumerate(PLV_BANDS):
        lo, hi = BANDS[name]
        x = mne.filter.filter_data(data.astype(np.float64), cfg.sfreq, lo, hi, verbose=False)
        z = np.exp(1j * np.angle(hilbert(x, axis=-1)))
        for i, s in enumerate(starts):
            seg = z[:, s:s + w]
            out[i, b] = np.abs(seg @ seg.conj().T) / w
    return out


# ---------------- graph metrics (weighted, undirected) ----------------
def strength(A: np.ndarray) -> np.ndarray:
    A = A.copy(); np.fill_diagonal(A, 0)
    return A.sum(-1)


def clustering(A: np.ndarray) -> np.ndarray:
    """Onnela weighted clustering coefficient."""
    A = A.copy(); np.fill_diagonal(A, 0)
    W = np.cbrt(A / (A.max() + 1e-12))
    k = (A > 0).sum(1)
    tri = np.diag(W @ W @ W)
    return np.where(k > 1, tri / (k * (k - 1) + 1e-12), 0.0)


def global_efficiency(A: np.ndarray) -> float:
    A = A.copy(); np.fill_diagonal(A, 0)
    L = np.where(A > 1e-6, 1.0 / (A + 1e-12), 0)
    D = shortest_path(L, directed=False)
    n = A.shape[0]
    with np.errstate(divide="ignore"):
        inv = np.where(np.isfinite(D) & (D > 0), 1.0 / D, 0)
    return float(inv.sum() / (n * (n - 1)))


def metrics(A: np.ndarray) -> dict:
    return {"efficiency": global_efficiency(A),
            "clustering": float(clustering(A).mean()),
            "mean_strength": float(strength(A).mean())}
