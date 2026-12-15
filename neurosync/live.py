"""Live analysis: run the trained digital twin on ANY recording (PhysioNet subject or uploaded file)
and turn the result into the JSON the dashboard draws. Shared by the export pipeline and the API."""
from __future__ import annotations

import re
import time

import numpy as np
import torch
import mne

from .config import ART_DIR, CHANNELS, REGIONS, ModelConfig, PipelineConfig, TrainConfig
from .dataset import process_subject, graphs_from_raw, normalise, CALIB_SEC
from .model import NeuroSyncNet
from . import anomaly as an

IU = np.triu_indices(len(CHANNELS), 1)
r = lambda a, d=3: np.round(np.asarray(a, dtype=np.float64), d).tolist()

# legacy 10-20 names -> modern names
ALIASES = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def load_model(path=None) -> NeuroSyncNet:
    ck = torch.load(path or ART_DIR / "neurosync.pt", map_location="cpu")
    m = NeuroSyncNet(ModelConfig(**{**ck["mcfg"], "horizons": tuple(ck["mcfg"]["horizons"])}), ck["n_subjects"])
    m.load_state_dict(ck["state"]); m.eval()
    return m


def fused_scores(model, d, calib):
    """Per-region anomaly (z vs personal baseline) fusing twin surprise, state and network deviation."""
    A = d["P"].mean(1)
    Xp, Ap = an.twin_rollout(model, d["Xn"], A)
    err = an.node_surprise(d["Xn"], A, Xp, Ap)
    z, s_twin = an.score_windows(err, *an.calibrate(err, calib))
    feat_dev = np.abs(d["Xn"]).mean(-1)
    con_dev = np.abs(A - A[:calib].mean(0)).mean(-1)
    zf = (feat_dev - feat_dev[:calib].mean(0)) / (feat_dev[:calib].std(0) + 1e-6)
    zc = (con_dev - con_dev[:calib].mean(0)) / (con_dev[:calib].std(0) + 1e-6)
    z_fused = (z + zf + zc) / 3
    s_fused = np.convolve(np.sort(z_fused, 1)[:, -3:].mean(1), np.ones(3) / 3, "same")
    return A, Ap, z_fused, s_fused, s_twin


def find_events(score, z, times, calib, min_len=4):
    """Contiguous stretches above the alarm threshold (99th pct of the baseline minute, at least 3)."""
    thr = max(3.0, float(np.percentile(score[calib // 4:calib], 99)))
    on = score > thr
    on[:calib] = False
    events, i = [], 0
    while i < len(on):
        if on[i]:
            j = i
            while j < len(on) and on[j]:
                j += 1
            if j - i >= min_len:
                zz = z[i:j].mean(0)
                top = [int(k) for k in np.argsort(zz)[::-1][:3]]
                events.append({"start": times[i], "end": times[j - 1], "peak": float(score[i:j].max()),
                               "top": top, "top_names": [CHANNELS[k] for k in top]})
            i = j
        else:
            i += 1
    return thr, events


def subject_view(model, d, sid: str, pcfg=PipelineConfig()) -> dict:
    t0 = time.time()
    calib = int(CALIB_SEC / pcfg.step_sec)
    if "Xn" not in d:
        d["Xn"], _ = normalise(d["X"], pcfg.step_sec)
    A, Ap, z, s, s_twin = fused_scores(model, d, calib)
    W = len(d["X"])
    times = (np.arange(W) * pcfg.step_sec + pcfg.win_sec / 2).round(2).tolist()
    thr, events = find_events(s, z, times, calib)
    rep = dict(d["report"]); rep["model_sec"] = round(time.time() - t0, 2)
    return {
        "id": sid, "report": rep, "times": times, "threshold": round(thr, 2), "events": events,
        "label": r(d["y"], 2), "score": r(s, 2), "score_twin": r(s_twin, 2),
        "node_z": r(np.clip(z, -5, 30), 2),
        "bands": r(np.clip(d["Xn"][:, :, :5], -6, 12), 2),
        "A_obs": r(A[:, IU[0], IU[1]]),
        "A_twin": r(np.nan_to_num(Ap[:, IU[0], IU[1]], nan=0)),
        "eeg": {"fs": 64, "data": r(d["eeg"], 0)},
    }


# ------------------------------------------------------------------ inputs
def physionet(subject: int, inject: bool, pcfg=PipelineConfig()) -> dict:
    d = process_subject(subject, TrainConfig().runs, inject, pcfg)
    d["report"]["seen_in_training"] = subject in TrainConfig().train_subjects
    return d


def _canon(name: str) -> str:
    n = re.sub(r"^(EEG|eeg)\s*", "", name).split("-")[0].strip(" .").upper()
    n = ALIASES.get(n, n)
    for c in CHANNELS:
        if c.upper() == n:
            return c
    return name


def upload(path: str, inject: bool, pcfg=PipelineConfig(), max_sec=300.0) -> dict:
    """Any MNE-readable EEG file (EDF/BDF/FIF/BrainVision/EEGLAB) with standard 10-20 channels."""
    raw = mne.io.read_raw(path, preload=True, verbose=False)
    raw.rename_channels({ch: _canon(ch) for ch in raw.ch_names})
    have = [c for c in CHANNELS if c in raw.ch_names]
    missing = [c for c in CHANNELS if c not in have]
    if len(missing) > 4:
        raise ValueError(f"File needs the standard 10-20 channels; missing {', '.join(missing)}. "
                         f"Found: {', '.join(raw.ch_names[:25])}")
    raw.pick(have)
    raw.set_channel_types({c: "eeg" for c in have})
    if missing:  # add flat channels and interpolate them from neighbours
        info = mne.create_info(missing, raw.info["sfreq"], "eeg")
        raw.add_channels([mne.io.RawArray(np.zeros((len(missing), raw.n_times)), info, verbose=False)],
                         force_update_info=True)
        raw.info["bads"] = missing
    raw.reorder_channels(CHANNELS)
    raw.set_montage("standard_1020")
    if missing:
        raw.interpolate_bads(reset_bads=True, verbose=False)
    if raw.times[-1] > max_sec:
        raw.crop(0, max_sec)
    if raw.times[-1] < CALIB_SEC + 20:
        raise ValueError(f"Recording is {raw.times[-1]:.0f} s; need at least {CALIB_SEC + 20:.0f} s "
                         f"(the first {CALIB_SEC:.0f} s are used to learn this person's normal).")
    d = graphs_from_raw(raw, pcfg, inject, source="upload")
    d["report"]["interpolated"] = missing
    d["report"]["seen_in_training"] = False
    return d


def meta(pcfg=PipelineConfig(), mcfg=ModelConfig()) -> dict:
    from .data import electrode_positions
    from .config import BANDS
    return {"channels": CHANNELS, "regions": [REGIONS[c] for c in CHANNELS],
            "positions": r(electrode_positions(), 4), "edges": [list(map(int, e)) for e in zip(*IU)],
            "bands": list(BANDS), "step_sec": pcfg.step_sec, "win_sec": pcfg.win_sec,
            "context": mcfg.context, "calib_sec": CALIB_SEC}
