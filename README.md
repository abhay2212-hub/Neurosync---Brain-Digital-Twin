# 🧠 NeuroSync — Digital Twin of the Human Brain

**EEG → dynamic brain graphs → a continuous-time digital twin that forecasts, flags and *localises*
abnormal network dynamics, and simulates "what-if" interventions, all on a real-time 3D brain.**

`PyTorch` · `PyTorch Geometric` · `MNE-Python` · `Neural ODEs` · `Transformers` · `Contrastive learning` · `FastAPI` · `Three.js`

> Why this exists: see **[RESEARCH.md](RESEARCH.md)**. It covers the reader shortage, EEG-driven misdiagnosis, who is
> affected, the market, and the gaps in today's tools (black-box per-channel detectors, poor cross-subject transfer,
> no accessible EEG-only digital twin).

---

## What it does

| Capability | How |
|---|---|
| **Signal processing** | MNE pipeline: 60 Hz notch, 1–45 Hz band-pass, common-average reference, **ICA ocular-artifact removal** (Fp1/Fp2 as EOG proxies, capped at 2 components) |
| **Brain graphs** | 2 s sliding windows (0.5 s hop) → 19 nodes (10-20 montage) with 8 features (5 log band powers δθαβγ, Hjorth mobility/complexity, line length); edges = **phase-locking value** in 4 bands |
| **Spatio-temporal encoder** | Per snapshot: **PyG `DenseGCNConv`** (weighted) + **edge-biased multi-head graph attention** (connectivity injected as a learnable per-head attention bias). Across time: a **Transformer** over each region's history |
| **Continuous-time dynamics** | A **graph Neural ODE** `dz/dt = −λ⊙z + tanh(W_s z + W_n Â z + φ(t)) + u`, integrated with a hand-written RK4 solver, so the twin forecasts at *any* real-valued horizon |
| **Cross-subject generalisation** | **Self-supervised contrastive pre-training** (NT-Xent over channel/edge dropout, amplitude shift and noise augmentations) + **gradient-reversal subject discriminator**; personal-baseline calibration |
| **Anomaly detection** | Per-region fusion of (1) twin surprise (forecast error), (2) state deviation and (3) network deviation vs the person's own baseline, giving an alarm score **and a localisation map** |
| **Counterfactual simulation** | *Virtual lesion* (remove a region's couplings) or *virtual stimulation* (latent drive + stronger coupling), rolled forward through the learned ODE; compares global efficiency, clustering and indirect regional coupling changes |
| **3D visualisation** | Three.js: procedural cortex with a GLSL activation shader, glowing connectivity arcs with signal particles, bloom; Observed / Twin-forecast / Divergence modes; band-power maps; EEG trace strip; anomaly timeline; counterfactual lab; model card |

## Architecture

```
 raw EEG (PhysioNet EEGBCI, 19 ch @160 Hz)
   │  notch · band-pass · CAR · ICA                      neurosync/preprocess.py
   ▼
 sliding windows ──► node features X_t (19×8)            neurosync/preprocess.py
                └──► PLV adjacency A_t (4×19×19)         neurosync/connectivity.py
   ▼
 ┌──────────────────── NeuroSyncNet (neurosync/model.py) ────────────────────┐
 │ SpatialBlock ×2  : DenseGCNConv(A_t) → edge-biased graph attention → FFN  │
 │ Temporal Transformer over the last 8 snapshots (per region)               │
 │ z(t0) ──► Graph Neural ODE (RK4) ──► z(t0+τ), any τ ∈ ℝ+, optional drive u│
 │ decoders: X̂(t0+τ) (residual MLP), Â(t0+τ) (bilinear + prior)             │
 └───────────────────────────────────────────────────────────────────────────┘
   ├─► forecasting loss            (stage 2)              neurosync/train.py
   ├─► NT-Xent + GRL subject loss  (stage 1, pre-train)   neurosync/train.py
   ├─► anomaly + localisation                             neurosync/anomaly.py
   └─► counterfactual rollouts                            neurosync/counterfactual.py
                     ▼
  web/data/session.json  ─►  FastAPI (server/app.py)  ─►  Three.js dashboard (web/)
```

## Evaluation protocol (honest by design)
* **Train:** real EEG from PhysioNet EEGBCI subjects 1–8 (eyes-open, eyes-closed and task runs).
* **Test:** subjects 9–10, **never seen in training** (cross-subject).
* **Forecasting:** compared against the *persistence* baseline (predict the last observed graph), which is strong because
  windows overlap by 75%. Ablation: identical model **without** contrastive pre-training.
* **Anomaly detection:** realistic focal-onset seizures (≈3 Hz spike-and-wave, focal start, distance-based propagation,
  amplitude ramp) are injected into the held-out subjects' real EEG **before** preprocessing. That gives exact ground truth
  for onset, duration and focus. The first 60 s serve as the personal baseline. Reported: AUROC/AUPRC, detection latency
  at a 99th-percentile-of-baseline threshold, top-3 focus localisation, and an **amplitude sweep** vs classical
  band-power and connectivity detectors.

## Results
Real PhysioNet EEG, CPU-only, ~184 k parameters. Full log: `artifacts/train_log.txt` · all numbers: `artifacts/metrics.json`.

**Cross-subject forecasting (held-out subjects 9–10, mean over 0.5 / 1 / 2 s horizons)**

| Model | Node-feature MSE | Edge (PLV) MSE |
|---|---|---|
| Persistence baseline | 1.296 | 0.00681 |
| NeuroSync + contrastive pre-training (deployed) | 1.068 (**−17.6%**) | 0.00620 (**−9.0%**) |
| NeuroSync, no pre-training (ablation) | **0.942 (−27.3%)** | **0.00604 (−11.3%)** |

> Honest finding: at this scale (8 training subjects, 6 pre-training epochs) contrastive pre-training did **not** improve
> forecasting. The gradient-reversal discriminator did make embeddings more subject-invariant (subject accuracy fell from 0.69
> to 0.34 during pre-training). Pre-training is designed to pay off with large *unlabelled* multi-subject corpora (e.g. all 109
> EEGBCI subjects or TUH). That is the obvious next experiment.

**Seizure detection on held-out subjects (AUROC, injected focal seizures, amplitude ×2.5)**

| Subject | NeuroSync fused | Twin surprise only | Band-power baseline | Connectivity baseline |
|---|---|---|---|---|
| S009 | **0.978** | 0.917 | 0.970 | 0.973 |
| S010 | 0.816 | 0.359 | 0.705 | **0.837** |

**Amplitude sweep (mean AUROC):** NeuroSync fused beats the band-power detector at every amplitude
(0.464 / 0.691 / 0.791 / 0.897 vs 0.432 / 0.643 / 0.753 / 0.837 at ×0.6 / 1.0 / 1.5 / 2.5). The connectivity detector stays
slightly ahead (0.554 / 0.757 / 0.840 / 0.905). Network-level features are the strongest single signal, which supports the
graph-based premise.

**Seizure-focus localisation: 6 / 6 seizures (100%)**. The true focus was always in NeuroSync's top-3 regions within 6 s of onset
(e.g. T7 → [T7, F7, P8]; P4+O2 → [P4, O2, C4]; C3 → [C3, F7, T7]).

**Mean detection latency** (99th-percentile-of-baseline threshold): fused 1.5–2.5 s, band power 0–1.2 s, connectivity 2.0–2.3 s.

> Why is "twin surprise only" weak? Forecast error measures *change*. Once a seizure becomes the new steady state, the twin
> predicts it well. That is why the detector fuses dynamic surprise with state and network deviation.

## Run it

```powershell
pip install -r requirements.txt
python -m neurosync.pipeline            # downloads EEG (~10 MB), trains, evaluates, exports web/data/session.json
python -m uvicorn server.app:app --port 8010
# open http://localhost:8010
```
* `--quick` short smoke run · `--offline` synthetic EEG, no internet · `--export-only` re-export without retraining
* Without the API, the dashboard still works as a static site (`python -m http.server -d web`), using precomputed counterfactuals.
* Tests: `python -m pytest -q`
* Raw EDFs are cached in `~/mne_data` (override with `NEUROSYNC_RAW`).

## Deploy

**Frontend → Vercel (static).** `vercel.json` serves only `web/`. `.vercelignore` hides the Python code, so Vercel doesn't try
to build a FastAPI function: PyTorch + MNE are far over Vercel's serverless size limit. With no backend, the site runs in
demo mode (precomputed data and what-if results).

**Live backend → any Docker host** (Render, Railway, Fly.io, Hugging Face Spaces):
```bash
docker build -t neurosync . && docker run -p 7860:7860 neurosync     # local test
```
On Render: New → Web Service → this repo → runtime *Docker* (it sets `$PORT` automatically).
Then put the backend URL in `web/config.js` (`window.NEUROSYNC_API = 'https://your-app.onrender.com'`) and redeploy Vercel.
Live analysis, uploads and live what-if then work from the Vercel site. Restrict CORS with `NEUROSYNC_CORS=https://your-site.vercel.app`.

## Dashboard tour (plain-language UI)
1. **Recording:** pick a demo person, type **any PhysioNet person (1–109)** to download and analyse them live (~20 s), or
   **upload your own EEG file** (.edf/.bdf/.fif…; standard 10-20 channels, legacy T3/T4/T5/T6 names and up to 4 missing
   channels handled by interpolation). Chips show the provenance: real or uploaded, seen in training or not, how many
   eye-blink components ICA removed, and processing time.
2. **What the AI found:** events the model detected *by itself*, each checked against the inserted test seizures
   ("matches", "found the right region", "false alarm", "missed").
3. The **real cortex** (FreeSurfer fsaverage, via nilearn) lights up where activity is unusual *for this person*. The status
   card says in one sentence what is happening. Lines show regions working in sync, the AI's prediction, or where it was surprised.
4. **What if…?** "What if the left temporal lobe were switched off at 79 s?" The twin simulates 8 s ahead and answers
   in plain English, showing the 20 most-affected connections.
5. **How it works** and **How accurate is it?** explain everything for non-experts, with technical tables tucked away.

## Project layout
```
neurosync/   config · data · preprocess · connectivity · dataset · model · train · anomaly · counterfactual · live · brain_mesh · pipeline
server/      FastAPI app (live counterfactual API + static hosting)
web/         index.html · style.css · app.js (Three.js) · data/session.json · data/brain.json (cortex mesh)
tests/       unit tests (signal→graph, injection, metrics, RK4, model, counterfactual)
artifacts/   neurosync.pt · metrics.json · train_log.txt
RESEARCH.md  problem, users, market, competing solutions, gaps
```

## Limitations
Seizures are synthetic, injected into real EEG, so the next step is CHB-MIT and the TUH Seizure Corpus. Scalp PLV is affected by
volume conduction (wPLI or source-space connectivity would help). The cohort is small (10 subjects). This is a research
prototype, **not a medical device**.
