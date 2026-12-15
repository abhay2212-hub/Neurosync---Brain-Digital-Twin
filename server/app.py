"""NeuroSync API + dashboard server.

    python -m uvicorn server.app:app --port 8010      (from the project root)

Endpoints
  GET  /api/health
  POST /api/analyze        {"subject": 1-109, "seizures": bool}  -> live analysis of a PhysioNet recording
  POST /api/upload         multipart EEG file (+ seizures)       -> live analysis of your own recording
  POST /api/counterfactual {"id", "time", "node", "kind"}        -> what-if simulation through the twin
"""
from __future__ import annotations

import os
import tempfile
import threading
import uuid

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from neurosync.config import ART_DIR, ROOT, CHANNELS, PipelineConfig
from neurosync.counterfactual import simulate
from neurosync import live

app = FastAPI(title="NeuroSync", version="2.0")
# allow the static dashboard (e.g. on Vercel) to call this API from another domain
app.add_middleware(CORSMiddleware, allow_origins=os.environ.get("NEUROSYNC_CORS", "*").split(","),
                   allow_methods=["GET", "POST"], allow_headers=["*"])
IU = np.triu_indices(len(CHANNELS), 1)
PCFG = PipelineConfig()
_model = None
_recordings: dict[str, dict] = {}       # id -> processed graphs (for counterfactuals)
_lock = threading.Lock()


def model():
    global _model
    if _model is None:
        _model = live.load_model()
    return _model


@app.get("/api/health")
def health():
    return {"ok": (ART_DIR / "neurosync.pt").exists()}


class AnalyzeReq(BaseModel):
    subject: int = Field(ge=1, le=109)
    seizures: bool = True


@app.post("/api/analyze")
def analyze(req: AnalyzeReq):
    sid = f"S{req.subject:03d}" + ("" if req.seizures else "-clean")
    with _lock:
        try:
            d = live.physionet(req.subject, req.seizures, PCFG)
        except Exception as e:
            raise HTTPException(502, f"Could not load PhysioNet subject {req.subject}: {e}")
        if d["report"]["source"] != "physionet-eegbci":
            raise HTTPException(502, "PhysioNet download failed (no internet?)")
        _recordings[sid] = d
        return live.subject_view(model(), d, sid, PCFG)


@app.post("/api/upload")
async def upload(file: UploadFile = File(...), seizures: bool = Form(False)):
    ext = os.path.splitext(file.filename or "")[1].lower()
    if ext not in {".edf", ".bdf", ".fif", ".vhdr", ".set", ".gdf"}:
        raise HTTPException(400, "Please upload an EEG file (.edf, .bdf, .fif, .gdf, .set or .vhdr)")
    data = await file.read()
    if len(data) > 200 * 1024 * 1024:
        raise HTTPException(413, "File larger than 200 MB")
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "upload" + ext)
        with open(path, "wb") as f:
            f.write(data)
        with _lock:
            try:
                d = live.upload(path, seizures, PCFG)
            except ValueError as e:
                raise HTTPException(422, str(e))
            except Exception as e:
                raise HTTPException(422, f"Could not read this file: {e}")
            sid = "U-" + uuid.uuid4().hex[:6]
            d["report"]["filename"] = file.filename
            _recordings[sid] = d
            return live.subject_view(model(), d, sid, PCFG)


class CFRequest(BaseModel):
    id: str
    time: float
    node: int = Field(ge=0, lt=len(CHANNELS))
    kind: str = Field(pattern="^(lesion|stimulate)$")
    strength: float = Field(1.0, ge=0.0, le=3.0)
    horizon: float = Field(8.0, gt=0, le=30)


@app.post("/api/counterfactual")
def counterfactual(req: CFRequest):
    d = _recordings.get(req.id)
    if d is None and req.id.startswith("S") and req.id[1:4].isdigit():   # demo subjects
        d = live.physionet(int(req.id[1:4]), not req.id.endswith("-clean"), PCFG)
        _recordings[req.id] = d
    if d is None:
        raise HTTPException(404, "Recording not loaded - analyse it first")
    if "Xn" not in d:
        d["Xn"], _ = live.normalise(d["X"], PCFG.step_sec)
    C = model().cfg.context
    t = int(np.clip(round((req.time - PCFG.win_sec / 2) / PCFG.step_sec), C - 1, len(d["Xn"]) - 1))
    A = d["P"].mean(1)
    o = simulate(model(), d["Xn"][t - C + 1:t + 1], A[t - C + 1:t + 1], req.node, req.kind,
                 req.strength, req.horizon)
    r = lambda a, k=6: np.round(np.asarray(a, float), k).tolist()
    return {"time": req.time, "t": o["t"], "delta_strength": r(o["delta_strength"]),
            "delta_power": r(o["delta_power"]),
            "eff_f": r(o["factual"]["efficiency"]), "eff_cf": r(o["counterfactual"]["efficiency"]),
            "clu_f": r(o["factual"]["clustering"]), "clu_cf": r(o["counterfactual"]["clustering"]),
            "A_f": r(o["A_factual"][IU]), "A_cf": r(o["A_counterfactual"][IU])}


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
