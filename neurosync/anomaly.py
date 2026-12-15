"""Anomaly detection = "the brain did something its digital twin did not expect".

For every window the twin forecasts the next graph from the preceding context. The per-region
surprise (feature + connectivity forecast error) is z-scored against the subject's own baseline
minute, giving an interpretable, *localised* anomaly map."""
from __future__ import annotations

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score


@torch.no_grad()
def twin_rollout(model, Xn: np.ndarray, A: np.ndarray, bs: int = 256):
    """1-step-ahead predictions for every window t >= context. Returns predicted X, A (NaN-padded)."""
    model.eval()
    C = model.cfg.context
    W, N, Fd = Xn.shape
    X_t, A_t = torch.from_numpy(Xn).float(), torch.from_numpy(A).float()
    Xp = np.full((W, N, Fd), np.nan, np.float32)
    Ap = np.full((W, N, N), np.nan, np.float32)
    idx = list(range(C - 1, W - 1))
    ts = torch.tensor([1.0])
    for i in range(0, len(idx), bs):
        b = idx[i:i + bs]
        Xc = torch.stack([X_t[t - C + 1:t + 1] for t in b])
        Ac = torch.stack([A_t[t - C + 1:t + 1] for t in b])
        out = model(Xc, Ac, ts)
        Xp[[t + 1 for t in b]] = out["X"][:, 0].numpy()
        Ap[[t + 1 for t in b]] = out["A"][:, 0].numpy()
    return Xp, Ap


def node_surprise(Xn, A, Xp, Ap, edge_w: float = 20.0):
    n = A.shape[-1]
    off = 1 - np.eye(n)
    ef = ((Xp - Xn) ** 2).mean(-1)
    ea = (((Ap - A) ** 2) * off).sum(-1) / (n - 1)
    return ef + edge_w * ea                                   # (W, N)


def calibrate(err: np.ndarray, calib_windows: int):
    base = err[:calib_windows]
    base = base[~np.isnan(base).any(-1)]
    mu, sd = base.mean(0), base.std(0) + 1e-6
    return mu, sd


def score_windows(err, mu, sd, top_k=3, smooth=3):
    z = (err - mu) / sd
    z = np.nan_to_num(z, nan=0.0)
    glob = np.sort(z, axis=1)[:, -top_k:].mean(1)
    if smooth > 1:
        glob = np.convolve(glob, np.ones(smooth) / smooth, mode="same")
    return z, glob


def evaluate(scores: dict, y: np.ndarray, valid: np.ndarray):
    lab = (y > 0.5)[valid]
    return {k: {"auroc": float(roc_auc_score(lab, s[valid])),
                "auprc": float(average_precision_score(lab, s[valid]))} for k, s in scores.items()}


def localisation(z: np.ndarray, seizures: list, channels: list, step_sec: float, win_sec: float):
    """Is the seizure focus among the top-3 most anomalous regions during the first 6 s?"""
    hits = []
    for sz in seizures:
        a = int(sz["onset"] / step_sec)
        b = int((sz["onset"] + 6) / step_sec)
        mean_z = z[a:b].mean(0)
        top3 = [channels[i] for i in np.argsort(mean_z)[::-1][:3]]
        hits.append({"focus": sz["focus"], "top3": top3, "hit": bool(set(top3) & set(sz["focus"]))})
    return hits
