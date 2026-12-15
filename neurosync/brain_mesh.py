"""Export a real human cortex (FreeSurfer fsaverage5 pial surface, via nilearn) and the
19 electrode positions projected onto it, for the 3D viewer.

    python -m neurosync.brain_mesh      -> web/data/brain.json
"""
from __future__ import annotations

import json
import numpy as np

from .config import CHANNELS, WEB_DATA
from .data import electrode_positions


def build() -> dict:
    from nilearn import datasets, surface
    fs = datasets.fetch_surf_fsaverage("fsaverage5")
    hemis = {}
    allv = []
    for h in ("left", "right"):
        m = surface.load_surf_mesh(fs[f"pial_{h}"])
        sulc = np.asarray(surface.load_surf_data(fs[f"sulc_{h}"]), float)
        v = np.asarray(m.coordinates, float)
        allv.append(v)
        hemis[h] = {"v": v, "f": np.asarray(m.faces, int), "sulc": sulc}
    V = np.concatenate(allv)
    center = (V.min(0) + V.max(0)) / 2
    center[2] -= 10                                   # rays from slightly below the centre of the brain

    # Electrodes: standard 10-20 head coords (m) are ~ fsaverage space (mm). Project each one along
    # the ray from the centre to the outermost cortical vertex in that direction.
    E = electrode_positions() * 1000.0
    U = (V - center); R = np.linalg.norm(U, axis=1); U /= R[:, None]
    cortex, scalp = [], []
    for e in E:
        d = (e - center); d /= np.linalg.norm(d)
        cos = U @ d
        cand = np.where(cos > np.cos(np.deg2rad(6)))[0]
        i = cand[np.argmax(R[cand])] if len(cand) else int(np.argmax(cos))
        cortex.append(V[i]); scalp.append(V[i] + d * 14)
    r = lambda a, k=1: np.round(np.asarray(a, float), k).ravel().tolist()
    return {
        "source": "FreeSurfer fsaverage5 pial surface (via nilearn); electrodes: standard 10-20 montage (MNE)",
        "center": r(center),
        "hemis": {h: {"v": r(d["v"]), "f": d["f"].ravel().tolist(), "sulc": r(d["sulc"], 2)} for h, d in hemis.items()},
        "electrodes": {"names": CHANNELS, "cortex": r(cortex), "scalp": r(scalp)},
    }


def main():
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    out = WEB_DATA / "brain.json"
    out.write_text(json.dumps(build(), separators=(",", ":")))
    print(f"wrote {out} ({out.stat().st_size/1e6:.2f} MB)")


if __name__ == "__main__":
    main()
