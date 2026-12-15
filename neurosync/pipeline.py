"""End-to-end NeuroSync pipeline.

    python -m neurosync.pipeline            # full run (download, preprocess, train, evaluate, export)
    python -m neurosync.pipeline --quick    # fewer epochs, for a smoke test
    python -m neurosync.pipeline --offline  # synthetic EEG only (no internet)

Produces artifacts/neurosync.pt, artifacts/metrics.json and web/data/session.json (consumed by the 3D dashboard)."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch

from .config import (CHANNELS, REGIONS, BANDS, ART_DIR, WEB_DATA, PipelineConfig, ModelConfig, TrainConfig)
from .dataset import process_subject, normalise, GraphSequences, CALIB_SEC
from .train import build_model, pretrain, finetune, evaluate_forecast
from . import anomaly as an
from .counterfactual import simulate
from .live import subject_view, meta as live_meta

IU = np.triu_indices(len(CHANNELS), 1)
r = lambda a, d=3: np.round(np.asarray(a, dtype=np.float64), d).tolist()


def load_subjects(ids, runs, inject, pcfg, offline, log):
    out = []
    for s in ids:
        t0 = time.time()
        d = process_subject(s, runs, inject, pcfg, offline)
        d["Xn"], d["norm"] = normalise(d["X"], pcfg.step_sec)
        out.append(d)
        log(f"  subject {s:3d} [{d['report']['source']}] windows={len(d['X'])} "
            f"ICA-excluded={d['report']['ica_excluded']} ({time.time()-t0:.1f}s)")
    return out


def detection_latency(score, calib, seizures, step, thr_q=99):
    thr = np.percentile(score[calib // 4:calib], thr_q)
    out = []
    for sz in seizures:
        a, b = int(sz["onset"] / step), int((sz["onset"] + sz["duration"]) / step)
        hit = np.nonzero(score[a:b] > thr)[0]
        out.append(float(hit[0] * step) if len(hit) else float(sz["duration"]))
    return out


def analyse(model, d, calib, pcfg):
    """Twin-surprise, state-deviation and fused anomaly scores + baselines for one subject."""
    A = d["P"].mean(1)
    Xp, Ap = an.twin_rollout(model, d["Xn"], A)
    err = an.node_surprise(d["Xn"], A, Xp, Ap)
    z, s_twin = an.score_windows(err, *an.calibrate(err, calib))
    feat_dev = np.abs(d["Xn"]).mean(-1)                       # deviation from personal baseline
    _, s_feat = an.score_windows(feat_dev, *an.calibrate(feat_dev, calib))
    con_dev = np.abs(A - A[:calib].mean(0)).mean(-1)
    _, s_con = an.score_windows(con_dev, *an.calibrate(con_dev, calib))
    zf = (feat_dev - feat_dev[:calib].mean(0)) / (feat_dev[:calib].std(0) + 1e-6)
    zc = (con_dev - con_dev[:calib].mean(0)) / (con_dev[:calib].std(0) + 1e-6)
    z_fused = (z + zf + zc) / 3                                # dynamics surprise + state + network
    s_fused = np.convolve(np.sort(z_fused, 1)[:, -3:].mean(1), np.ones(3) / 3, "same")
    valid = np.arange(len(s_twin)) >= calib
    scores = {"neurosync_fused": s_fused, "neurosync_twin_only": s_twin,
              "bandpower_baseline": s_feat, "connectivity_baseline": s_con}
    ev = an.evaluate(scores, d["y"], valid)
    lat = {k: detection_latency(v, calib, d["report"]["seizures"], pcfg.step_sec) for k, v in scores.items()}
    return {"Ap": Ap, "z_fused": z_fused, "s_fused": s_fused, "s_twin": s_twin, "eval": ev, "latency": lat}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--offline", action="store_true")
    ap.add_argument("--no-ablation", action="store_true")
    ap.add_argument("--export-only", action="store_true", help="reuse artifacts/neurosync.pt + metrics.json")
    args = ap.parse_args(argv)

    pcfg, mcfg, tcfg = PipelineConfig(), ModelConfig(), TrainConfig()
    if args.quick:
        tcfg.pretrain_epochs, tcfg.finetune_epochs = 1, 2
    ART_DIR.mkdir(exist_ok=True); WEB_DATA.mkdir(parents=True, exist_ok=True)
    logs = []
    def log(m):
        print(m, flush=True); logs.append(m)

    log("== 1. EEG ingestion + preprocessing (filter, notch, CAR, ICA) + dynamic PLV graphs")
    train = load_subjects(tcfg.train_subjects, tcfg.runs, False, pcfg, args.offline, log)
    test_clean = load_subjects(tcfg.test_subjects, tcfg.runs, False, pcfg, args.offline, log)
    test_sz = load_subjects(tcfg.test_subjects, tcfg.runs, True, pcfg, args.offline, log)

    ds_train, ds_val = GraphSequences(train, mcfg), GraphSequences(test_clean, mcfg)
    log(f"   train sequences: {len(ds_train)}   held-out-subject sequences: {len(ds_val)}")

    if args.export_only:
        from .model import NeuroSyncNet
        ck = torch.load(ART_DIR / "neurosync.pt")
        model = NeuroSyncNet(ModelConfig(**{**ck["mcfg"], "horizons": tuple(ck["mcfg"]["horizons"])}), ck["n_subjects"])
        model.load_state_dict(ck["state"]); model.eval()
        old = json.loads((ART_DIR / "metrics.json").read_text())
        hist_pre, hist_ft, n_params = old["pretrain"], old["finetune"], old["n_params"]
        results = {k: old[k] for k in ("forecast_pretrained", "forecast_scratch") if k in old}
    else:
        results = {}
        def train_variant(use_pretrain: bool):
            model = build_model(len(train), mcfg, tcfg.seed)
            hp = pretrain(model, ds_train, tcfg, log) if use_pretrain else []
            hf = finetune(model, ds_train, ds_val, tcfg, log)
            return model, hp, hf

        log("== 2. Contrastive pre-training + Neural-ODE forecasting (held-out subjects = cross-subject test)")
        model, hist_pre, hist_ft = train_variant(True)
        n_params = sum(p.numel() for p in model.parameters())
        results["forecast_pretrained"] = evaluate_forecast(model, ds_val)
        if not args.no_ablation:
            log("== 2b. Ablation: same model WITHOUT contrastive pre-training")
            m2, _, _ = train_variant(False)
            results["forecast_scratch"] = evaluate_forecast(m2, ds_val)
        torch.save({"state": model.state_dict(), "mcfg": mcfg.__dict__, "n_subjects": len(train)}, ART_DIR / "neurosync.pt")

    log("== 3. Anomaly detection on held-out subjects with injected focal seizures")
    calib = int(CALIB_SEC / pcfg.step_sec)
    subj_export, anom_eval, loc, latency = [], {}, [], {}
    for d in test_sz:
        A = d["P"].mean(1)
        a = analyse(model, d, calib, pcfg)
        Ap, z_fused, s_fused, s_twin, ev = a["Ap"], a["z_fused"], a["s_fused"], a["s_twin"], a["eval"]
        sid = d["report"]["subject"]
        anom_eval[f"S{sid:03d}"] = ev
        lc = an.localisation(z_fused, d["report"]["seizures"], CHANNELS, pcfg.step_sec, pcfg.win_sec)
        loc += lc
        log(f"   S{sid:03d}: " + "  ".join(f"{k} AUROC={v['auroc']:.3f}" for k, v in ev.items()))
        log(f"         latency(s): " + "  ".join(f"{k}={np.mean(v):.1f}" for k, v in a["latency"].items()))
        log(f"         localisation: " + "; ".join(f"{h['focus']}->{h['top3']} {'OK' if h['hit'] else 'miss'}" for h in lc))
        latency[f"S{sid:03d}"] = a["latency"]

        log(f"== 4. Counterfactual simulations for S{sid:03d}")
        anchors = [45.0] + [sz["onset"] + 2.0 for sz in d["report"]["seizures"][:1]]
        cfs = []
        C = mcfg.context
        for ta in anchors:
            t = int(ta / pcfg.step_sec)
            Xc, Ac = d["Xn"][t - C + 1:t + 1], A[t - C + 1:t + 1]
            res = {"time": ta, "lesion": [], "stimulate": []}
            for kind in ("lesion", "stimulate"):
                for node in range(len(CHANNELS)):
                    o = simulate(model, Xc, Ac, node, kind)
                    res[kind].append({
                        "delta_strength": r(o["delta_strength"], 6), "delta_power": r(o["delta_power"], 6),
                        "eff_f": r(o["factual"]["efficiency"], 4), "eff_cf": r(o["counterfactual"]["efficiency"], 4),
                        "clu_f": r(o["factual"]["clustering"], 4), "clu_cf": r(o["counterfactual"]["clustering"], 4),
                        "A_cf": r(o["A_counterfactual"][IU], 5), "A_f": r(o["A_factual"][IU], 5),
                    })
            res["t"] = r(o["t"], 2)
            cfs.append(res)

        view = subject_view(model, d, f"S{sid:03d}", pcfg)
        view["report"]["seen_in_training"] = False
        view["counterfactuals"] = cfs
        subj_export.append(view)

    log("== 5. Sensitivity sweep: seizure amplitude vs detection AUROC")
    sweep = {}
    for amp in (0.6, 1.0, 1.5, 2.5):
        per = {}
        for sidn in tcfg.test_subjects:
            d = process_subject(sidn, tcfg.runs, True, pcfg, args.offline, amp=amp)
            d["Xn"], _ = normalise(d["X"], pcfg.step_sec)
            for k, v in analyse(model, d, calib, pcfg)["eval"].items():
                per.setdefault(k, []).append(v["auroc"])
        sweep[str(amp)] = {k: float(np.mean(v)) for k, v in per.items()}
        log(f"   amp x{amp}: " + "  ".join(f"{k}={v:.3f}" for k, v in sweep[str(amp)].items()))
    results["amplitude_sweep"] = sweep
    results["latency"] = latency
    hits = sum(h["hit"] for h in loc)
    results.update({"anomaly": anom_eval, "localisation": loc, "localisation_top3_acc": hits / max(1, len(loc))})
    metrics = {"n_params": n_params, "pyg": __import__("neurosync.model", fromlist=["HAS_PYG"]).HAS_PYG,
               "pretrain": hist_pre, "finetune": hist_ft, **results,
               "data_source": train[0]["report"]["source"], "train_subjects": tcfg.train_subjects,
               "test_subjects": tcfg.test_subjects}
    (ART_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    if not args.export_only:
        (ART_DIR / "train_log.txt").write_text("\n".join(logs), encoding="utf8")

    session = {"meta": live_meta(pcfg, mcfg), "metrics": metrics, "subjects": subj_export}
    try:
        from .brain_mesh import main as export_brain
        export_brain()
    except Exception as e:  # nilearn missing -> dashboard falls back to a simple head model
        log(f"   (brain mesh export skipped: {e})")
    (WEB_DATA / "session.json").write_text(json.dumps(session, separators=(",", ":")))
    log(f"== done. params={n_params:,}  session.json={(WEB_DATA/'session.json').stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
