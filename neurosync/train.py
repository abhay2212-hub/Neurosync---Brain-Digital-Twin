"""Two-stage training:
  1) self-supervised contrastive pre-training (graph augmentations + NT-Xent) with a
     gradient-reversal subject discriminator -> subject-invariant brain-state embeddings
  2) continuous-time forecasting fine-tuning (node features + connectivity at future horizons)
"""
from __future__ import annotations

import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .config import ModelConfig, TrainConfig
from .model import NeuroSyncNet


# ---------------- augmentations for contrastive views ----------------
def augment(X, A, p_node=0.15, p_edge=0.2, noise=0.15):
    B, T, N, Fd = X.shape
    X, A = X.clone(), A.clone()
    keep = (torch.rand(B, 1, N, 1, device=X.device) > p_node).float()           # channel dropout
    X = X * keep
    A = A * keep * keep.transpose(-1, -2)
    e = (torch.rand(B, 1, N, N, device=X.device) > p_edge).float()
    e = torch.triu(e, 1); e = e + e.transpose(-1, -2) + torch.eye(N, device=X.device)
    A = A * e                                                                    # edge dropout
    gain = torch.randn(B, 1, 1, 1, device=X.device) * 0.5                       # cap/amplitude shift
    X[..., :5] = X[..., :5] + gain
    return X + noise * torch.randn_like(X), A


def nt_xent(a, b, tau):
    a, b = F.normalize(a, dim=-1), F.normalize(b, dim=-1)
    z = torch.cat([a, b])
    sim = z @ z.T / tau
    sim.fill_diagonal_(-1e9)
    n = a.size(0)
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(a.device)
    return F.cross_entropy(sim, target)


def forecast_loss(out, Xt, At):
    n = At.size(-1)
    off = 1 - torch.eye(n, device=At.device)
    lx = F.mse_loss(out["X"], Xt)
    la = ((out["A"] - At) ** 2 * off).sum() / (off.sum() * At.size(0) * At.size(1))
    return lx + 10 * la, lx.item(), la.item()


def pretrain(model, ds, tcfg: TrainConfig, log=print):
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=1e-4)
    dl = DataLoader(ds, batch_size=tcfg.batch_size, shuffle=True, drop_last=True)
    hist = []
    for ep in range(tcfg.pretrain_epochs):
        model.train(); t0 = time.time(); tot = acc = cnt = 0
        alpha = min(1.0, (ep + 1) / tcfg.pretrain_epochs)
        for X, A, _, _, sid in dl:
            X1, A1 = augment(X, A); X2, A2 = augment(X, A)
            z1, z2 = model.encode(X1, A1), model.encode(X2, A2)
            lc = nt_xent(model.proj(model.graph_embedding(z1)), model.proj(model.graph_embedding(z2)), tcfg.temperature)
            logits = model.subject_logits(z1, alpha)
            ladv = F.cross_entropy(logits, sid)
            loss = lc + tcfg.adv_weight * ladv
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += lc.item(); acc += (logits.argmax(-1) == sid).float().mean().item(); cnt += 1
        rec = {"epoch": ep + 1, "contrastive": tot / cnt, "subject_acc": acc / cnt}
        hist.append(rec)
        log(f"[pretrain] ep {ep+1}  nt-xent {rec['contrastive']:.3f}  subject-acc {rec['subject_acc']:.2f}  ({time.time()-t0:.0f}s)")
    return hist


def finetune(model, ds, val_ds, tcfg: TrainConfig, log=print):
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, tcfg.finetune_epochs)
    dl = DataLoader(ds, batch_size=tcfg.batch_size, shuffle=True, drop_last=True)
    hist = []
    for ep in range(tcfg.finetune_epochs):
        model.train(); t0 = time.time(); tot = cnt = 0
        for X, A, Xt, At, sid in dl:
            out = model(X, A)
            loss, _, _ = forecast_loss(out, Xt, At)
            loss = loss + 0.05 * F.cross_entropy(model.subject_logits(out["z0"]), sid)
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item(); cnt += 1
        sched.step()
        ev = evaluate_forecast(model, val_ds)
        rec = {"epoch": ep + 1, "train_loss": tot / cnt, **ev}
        hist.append(rec)
        log(f"[forecast] ep {ep+1}  train {rec['train_loss']:.3f}  val featMSE {ev['feat_mse']:.3f} "
            f"(persist {ev['persist_feat_mse']:.3f})  edgeMSE {ev['edge_mse']:.4f} (persist {ev['persist_edge_mse']:.4f})  ({time.time()-t0:.0f}s)")
    return hist


@torch.no_grad()
def evaluate_forecast(model, ds, bs=256):
    """Model vs persistence baseline (last observed graph), averaged over horizons."""
    model.eval()
    dl = DataLoader(ds, batch_size=bs)
    fx = fa = px = pa = n = 0.0
    for X, A, Xt, At, _ in dl:
        out = model(X, A)
        off = 1 - torch.eye(A.size(-1))
        k = Xt.size(1)
        fx += F.mse_loss(out["X"], Xt, reduction="sum").item() / Xt[0, 0].numel() / k
        px += F.mse_loss(X[:, -1:].expand_as(Xt), Xt, reduction="sum").item() / Xt[0, 0].numel() / k
        fa += (((out["A"] - At) ** 2) * off).sum().item() / off.sum().item() / k
        pa += (((A[:, -1:] - At) ** 2) * off).sum().item() / off.sum().item() / k
        n += X.size(0)
    return {"feat_mse": fx / n, "edge_mse": fa / n, "persist_feat_mse": px / n, "persist_edge_mse": pa / n}


def build_model(n_subjects, mcfg=ModelConfig(), seed=7):
    torch.manual_seed(seed); np.random.seed(seed)
    return NeuroSyncNet(mcfg, n_subjects)
