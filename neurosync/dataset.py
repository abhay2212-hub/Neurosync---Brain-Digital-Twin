"""Turns subjects into sequences of brain graphs (node features + connectivity)."""
from __future__ import annotations

import json
import numpy as np
import torch
from torch.utils.data import Dataset

from .config import CHANNELS, DATA_DIR, PipelineConfig, ModelConfig
from .data import load_eegbci, synthetic_raw, inject_seizure
from .preprocess import clean, spectral_features, window_labels
from .connectivity import dynamic_plv

# Seizure schedule for held-out subjects: (onset s, duration s, focus channels)
SEIZURE_PLAN = [(75, 18, ["T7"]), (135, 22, ["P4", "O2"]), (195, 20, ["C3"])]
CALIB_SEC = 60.0   # first minute of each subject is treated as the personal normal baseline


def graphs_from_raw(raw, pcfg=PipelineConfig(), inject=False, amp: float = 2.5, seed=0,
                    source="upload", subject=None) -> dict:
    """Raw MNE recording (19 standard channels) -> cleaned EEG, node features, PLV graphs, labels."""
    import time
    t0 = time.time()
    raw = raw.copy().load_data()
    if raw.info["sfreq"] != pcfg.sfreq:
        raw.resample(pcfg.sfreq)
    labels = np.zeros(raw.n_times, bool)
    seizures = []
    if inject:
        rng = np.random.default_rng(seed + (subject or 0))
        data = raw.get_data()
        for onset, dur, foc in SEIZURE_PLAN:
            if (onset + dur) * pcfg.sfreq >= raw.n_times:
                continue
            idx = [CHANNELS.index(c) for c in foc]
            data, lab = inject_seizure(data, pcfg.sfreq, onset, dur, idx, rng, amp=amp)
            labels |= lab
            seizures.append({"onset": onset, "duration": dur, "focus": foc})
        raw._data[:] = data
    cleaned, report = clean(raw, pcfg)
    data = cleaned.get_data()
    X = spectral_features(data, pcfg)
    P = dynamic_plv(data, pcfg)
    y = window_labels(labels, pcfg)
    report.update({"source": source, "subject": subject, "seizures": seizures, "amp": amp,
                   "n_windows": int(len(X)), "seconds": float(raw.n_times / pcfg.sfreq),
                   "processing_sec": round(time.time() - t0, 2)})
    # down-sampled cleaned EEG (µV, 64 Hz) for the trace viewer
    eeg = (data[:, ::max(1, int(round(pcfg.sfreq / 64)))] * 1e6).astype(np.float32)
    return {"X": X, "P": P, "y": y, "eeg": eeg, "report": report}


def process_subject(subject: int, runs, inject: bool, pcfg=PipelineConfig(), offline=False,
                    seed=0, amp: float = 2.5) -> dict:
    """PhysioNet EEGBCI subject -> graphs (cached on disk)."""
    cache = DATA_DIR / f"graphs_S{subject:03d}_{('sz%.1f' % amp) if inject else 'n'}.npz"
    if cache.exists():
        d = dict(np.load(cache, allow_pickle=True))
        d["report"] = json.loads(str(d["report"]))
        return d
    try:
        if offline:
            raise RuntimeError("offline")
        raw = load_eegbci(subject, runs)
        source = "physionet-eegbci"
    except Exception:
        raw = synthetic_raw(seed=subject)
        source = "synthetic"
    d = graphs_from_raw(raw, pcfg, inject, amp, seed, source, subject)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, **{**d, "report": json.dumps(d["report"])})
    return d


def normalise(X: np.ndarray, step_sec: float) -> tuple[np.ndarray, dict]:
    """Personal calibration: z-score features against the subject's own baseline minute."""
    n = max(8, int(CALIB_SEC / step_sec))
    mu, sd = X[:n].mean(0, keepdims=True), X[:n].std(0, keepdims=True) + 1e-6
    return ((X - mu) / sd).astype(np.float32), {"mu": mu, "sd": sd}


class GraphSequences(Dataset):
    """Each item: context of C graphs + targets at future horizons."""

    def __init__(self, subjects: list[dict], mcfg: ModelConfig = ModelConfig()):
        self.items = []
        self.mcfg = mcfg
        self.subj = []
        for sid, d in enumerate(subjects):
            X = torch.from_numpy(d["Xn"]).float()
            A = torch.from_numpy(d["P"].mean(1)).float()
            self.subj.append((X, A))
            H = max(mcfg.horizons)
            for t in range(mcfg.context - 1, len(X) - H):
                self.items.append((sid, t))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        sid, t = self.items[i]
        X, A = self.subj[sid]
        C = self.mcfg.context
        hs = torch.tensor(self.mcfg.horizons)
        return (X[t - C + 1:t + 1], A[t - C + 1:t + 1], X[t + hs], A[t + hs], sid)
