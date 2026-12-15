"""NeuroSyncNet: spatio-temporal GNN + Transformer encoder with a graph Neural ODE
for continuous-time forecasting of brain-network dynamics.

  EEG graphs (B,T,N,F),(B,T,N,N)
     │  SpatialBlock x L : DenseGCNConv (PyG, weighted)  +  edge-biased graph attention
     ▼
  node embeddings per snapshot (B,T,N,H)
     │  Temporal Transformer over each node's history (+ time encodings)
     ▼
  latent brain state z(t0) (B,N,H)
     │  Graph Neural ODE  dz/dt = f(z, A, t) + u      (RK4, any real-valued horizon)
     ▼
  z(t0+τ) ─► feature decoder  X̂(t0+τ)   and   bilinear edge decoder  Â(t0+τ)
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ModelConfig

try:  # PyTorch Geometric dense GCN (supports weighted adjacency)
    from torch_geometric.nn.dense import DenseGCNConv
    HAS_PYG = True
except Exception:  # pragma: no cover - fallback keeps the project runnable without PyG
    HAS_PYG = False

    class DenseGCNConv(nn.Module):
        def __init__(self, i, o):
            super().__init__(); self.lin = nn.Linear(i, o)

        def forward(self, x, adj, mask=None, add_loop=True):
            n = adj.size(-1)
            adj = adj + torch.eye(n, device=adj.device) if add_loop else adj
            d = adj.sum(-1).clamp(min=1).pow(-0.5)
            return (d.unsqueeze(-1) * adj * d.unsqueeze(-2)) @ self.lin(x)


def norm_adj(A: torch.Tensor) -> torch.Tensor:
    A = A * (1 - torch.eye(A.size(-1), device=A.device))
    return A / A.sum(-1, keepdim=True).clamp(min=1e-6)


class EdgeBiasedAttention(nn.Module):
    """Multi-head self-attention across electrodes, with connectivity strength injected as a
    learnable per-head additive bias (Graphormer-style) -> attention respects measured coupling."""

    def __init__(self, h: int, heads: int, p: float):
        super().__init__()
        self.h, self.heads = h, heads
        self.qkv = nn.Linear(h, 3 * h)
        self.out = nn.Linear(h, h)
        self.edge_scale = nn.Parameter(torch.ones(heads) * 2.0)
        self.drop = nn.Dropout(p)
        self.last_attn = None

    def forward(self, x, A):
        B, N, H = x.shape
        q, k, v = self.qkv(x).view(B, N, 3, self.heads, H // self.heads).permute(2, 0, 3, 1, 4)
        logits = q @ k.transpose(-1, -2) / math.sqrt(H // self.heads)
        logits = logits + self.edge_scale.view(1, -1, 1, 1) * A.unsqueeze(1)
        attn = self.drop(logits.softmax(-1))
        self.last_attn = attn.detach()
        return self.out((attn @ v).transpose(1, 2).reshape(B, N, H))


class SpatialBlock(nn.Module):
    def __init__(self, h, heads, p):
        super().__init__()
        self.gcn = DenseGCNConv(h, h)
        self.attn = EdgeBiasedAttention(h, heads, p)
        self.ff = nn.Sequential(nn.Linear(h, 2 * h), nn.GELU(), nn.Dropout(p), nn.Linear(2 * h, h))
        self.n1, self.n2, self.n3 = nn.LayerNorm(h), nn.LayerNorm(h), nn.LayerNorm(h)

    def forward(self, x, A):
        x = x + F.gelu(self.gcn(self.n1(x), A))
        x = x + self.attn(self.n2(x), A)
        return x + self.ff(self.n3(x))


class GraphODEFunc(nn.Module):
    """dz/dt = -λ⊙z + tanh(W_s z + W_n Â z + φ(t)) + u   (u = external drive, e.g. virtual stimulation)."""

    def __init__(self, h):
        super().__init__()
        self.ws, self.wn = nn.Linear(h, h), nn.Linear(h, h, bias=False)
        self.t_emb = nn.Linear(1, h)
        self.log_decay = nn.Parameter(torch.full((h,), -1.0))
        self.A, self.u = None, None
        self.nfe = 0

    def forward(self, t, z):
        self.nfe += 1
        msg = self.ws(z) + self.wn(norm_adj(self.A) @ z) + self.t_emb(t.view(1, 1, 1).expand(z.size(0), 1, 1))
        dz = -F.softplus(self.log_decay) * z + torch.tanh(msg)
        return dz + self.u if self.u is not None else dz


def odeint_rk4(func, z0, ts: torch.Tensor, step: float):
    """Fixed-step RK4 integrator returning the state at every (sorted, positive) time in `ts`."""
    out, z, t = [], z0, torch.zeros((), device=z0.device)
    for target in ts:
        while t < target - 1e-6:
            h = torch.minimum(torch.tensor(step, device=z.device), target - t)
            k1 = func(t, z); k2 = func(t + h / 2, z + h / 2 * k1)
            k3 = func(t + h / 2, z + h / 2 * k2); k4 = func(t + h, z + h * k3)
            z = z + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t = t + h
        out.append(z)
    return torch.stack(out, 1)  # (B, K, N, H)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, a):
        ctx.a = a; return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.a * g, None


class NeuroSyncNet(nn.Module):
    def __init__(self, cfg: ModelConfig = ModelConfig(), n_subjects: int = 8):
        super().__init__()
        self.cfg = cfg
        h = cfg.hidden
        self.inp = nn.Linear(cfg.n_feats, h)
        self.node_emb = nn.Parameter(torch.randn(cfg.n_nodes, h) * 0.1)  # electrode identity
        self.spatial = nn.ModuleList([SpatialBlock(h, cfg.heads, cfg.dropout) for _ in range(cfg.gnn_layers)])
        self.time_pos = nn.Parameter(torch.randn(cfg.context, h) * 0.1)
        layer = nn.TransformerEncoderLayer(h, cfg.heads, 2 * h, cfg.dropout, batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(layer, cfg.tf_layers, enable_nested_tensor=False)
        self.ode = GraphODEFunc(h)
        self.feat_dec = nn.Sequential(nn.Linear(h + cfg.n_feats, h), nn.GELU(), nn.Linear(h, cfg.n_feats))
        self.edge_u = nn.Linear(h, h)
        self.edge_mix = nn.Parameter(torch.tensor(1.0))
        self.edge_bias = nn.Parameter(torch.tensor(0.0))
        self.proj = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, 64))   # contrastive head
        self.subj_head = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, n_subjects))
        # start as an identity (persistence) forecaster; learn residual dynamics on top
        nn.init.zeros_(self.feat_dec[-1].weight); nn.init.zeros_(self.feat_dec[-1].bias)
        nn.init.normal_(self.edge_u.weight, std=0.01); nn.init.zeros_(self.edge_u.bias)

    # ---------------- encoder ----------------
    def encode(self, X, A):
        B, T, N, _ = X.shape
        x = self.inp(X) + self.node_emb
        x, a = x.reshape(B * T, N, -1), A.reshape(B * T, N, N)
        for blk in self.spatial:
            x = blk(x, a)
        x = x.view(B, T, N, -1).permute(0, 2, 1, 3).reshape(B * N, T, -1)
        x = self.temporal(x + self.time_pos[-T:])
        return x[:, -1].view(B, N, -1)                 # latent state at the last observed time

    def graph_embedding(self, z):
        return torch.cat([z.mean(1), z.amax(1)], -1)

    # ---------------- dynamics + decoding ----------------
    def rollout(self, z0, A_ctx, ts, drive=None):
        self.ode.A, self.ode.u = A_ctx, drive
        return odeint_rk4(self.ode, z0, ts, self.cfg.ode_step)

    def decode(self, zt, X_last, A_last):
        B, K, N, H = zt.shape
        Xh = X_last.unsqueeze(1) + self.feat_dec(torch.cat([zt, X_last.unsqueeze(1).expand(B, K, N, -1)], -1))
        u = self.edge_u(zt)
        logit = u @ u.transpose(-1, -2) / math.sqrt(H)
        prior = torch.logit(A_last.clamp(1e-3, 1 - 1e-3)).unsqueeze(1)
        Ah = torch.sigmoid(logit + self.edge_mix * prior + self.edge_bias)
        return Xh, Ah

    def forward(self, X, A, ts=None, A_ctx=None, drive=None):
        if ts is None:
            ts = torch.tensor(self.cfg.horizons, dtype=torch.float32, device=X.device)
        z0 = self.encode(X, A)
        A_ctx = A[:, -1] if A_ctx is None else A_ctx
        zt = self.rollout(z0, A_ctx, ts, drive)
        Xh, Ah = self.decode(zt, X[:, -1], A_ctx)
        return {"z0": z0, "zt": zt, "X": Xh, "A": Ah}

    def subject_logits(self, z0, alpha=1.0):
        return self.subj_head(GradReverse.apply(self.graph_embedding(z0), alpha))
