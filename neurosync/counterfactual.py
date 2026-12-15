"""Counterfactual connectivity simulation through the learned continuous-time dynamics.

Interventions act on the twin's latent ODE, not on the data:
  * lesion     - remove a region's couplings (row/col of A set to 0)      -> "what if this area were disconnected / resected?"
  * stimulate  - external drive u_i along the region's own latent state
                 + strengthened couplings                                -> "what if we stimulated here (tDCS/TMS-like)?"
The factual and counterfactual trajectories are rolled forward at fine time resolution and compared
with graph-theory metrics, so you see how the *whole network* reorganises."""
from __future__ import annotations

import numpy as np
import torch

from .connectivity import metrics, strength


def _drop(A, node):
    A = A.copy(); A[node, :] = 0; A[:, node] = 0
    return A


@torch.no_grad()
def simulate(model, Xc: np.ndarray, Ac: np.ndarray, node: int, kind: str = "lesion",
             strength_: float = 1.0, horizon: float = 8.0, res: float = 0.25):
    model.eval()
    X = torch.from_numpy(Xc).float().unsqueeze(0)
    A = torch.from_numpy(Ac).float().unsqueeze(0)
    ts = torch.arange(res, horizon + 1e-6, res)
    z0 = model.encode(X, A)
    A_ctx = A[:, -1]

    def run(A_use, drive):
        zt = model.rollout(z0, A_use, ts, drive)
        Xh, Ah = model.decode(zt, X[:, -1], A_use)
        return Xh[0].numpy(), Ah[0].numpy()

    Xf, Af = run(A_ctx, None)
    A_cf, drive = A_ctx.clone(), None
    if kind == "lesion":
        keep = torch.ones_like(A_cf); keep[:, node, :] = 0; keep[:, :, node] = 0
        keep[:, node, node] = 1
        A_cf = A_cf * (1 - strength_ * (1 - keep))
    elif kind == "stimulate":
        drive = torch.zeros_like(z0)
        drive[:, node] = strength_ * z0[:, node] / (z0[:, node].norm() + 1e-6) * 2.0
        A_cf[:, node, :] = (A_cf[:, node, :] * (1 + 0.6 * strength_)).clamp(max=1)
        A_cf[:, :, node] = A_cf[:, node, :]
    else:
        raise ValueError(kind)
    Xc_, Acf = run(A_cf, drive)

    met = lambda As: {k: [m[k] for m in map(metrics, As)] for k in ("efficiency", "clustering", "mean_strength")}
    return {
        "t": ts.numpy().tolist(),
        "factual": met(Af), "counterfactual": met(Acf),
        # indirect effect: coupling changes among the *other* regions (edges to the target excluded)
        "delta_strength": (strength(_drop(Acf[-1], node)) - strength(_drop(Af[-1], node))).tolist(),
        "delta_power": (Xc_[-1, :, :5] - Xf[-1, :, :5]).mean(-1).tolist(),
        "A_factual": Af[-1], "A_counterfactual": Acf[-1],
    }
