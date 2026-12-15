"""Fast unit tests (synthetic data only, no downloads):  python -m pytest -q"""
import numpy as np
import torch

from neurosync.config import CHANNELS, ModelConfig, PipelineConfig
from neurosync.data import synthetic_raw, inject_seizure
from neurosync.preprocess import clean, spectral_features
from neurosync.connectivity import dynamic_plv, global_efficiency, metrics
from neurosync.model import NeuroSyncNet, odeint_rk4
from neurosync.train import augment, nt_xent
from neurosync.counterfactual import simulate

N = len(CHANNELS)


def test_signal_to_graph_shapes():
    raw = synthetic_raw(seed=1, seconds=20)
    cleaned, rep = clean(raw, use_ica=False)
    data = cleaned.get_data()
    X = spectral_features(data, PipelineConfig())
    P = dynamic_plv(data, PipelineConfig())
    assert X.shape[1:] == (N, 8) and P.shape[1:] == (4, N, N)
    assert np.all(P <= 1 + 1e-5) and np.allclose(P[:, :, range(N), range(N)], 1, atol=1e-4)


def test_seizure_injection_labels_and_focus():
    raw = synthetic_raw(seed=2, seconds=30)
    d = raw.get_data()
    out, lab = inject_seizure(d, 160, 10, 8, [CHANNELS.index("T7")], np.random.default_rng(0))
    assert lab.sum() == 8 * 160
    gain = (out - d)[:, lab].std(1)
    assert gain.argmax() == CHANNELS.index("T7")


def test_graph_metrics():
    full, empty = np.ones((N, N)), np.eye(N)
    assert abs(global_efficiency(full) - 1.0) < 1e-6
    assert global_efficiency(empty) == 0.0
    assert set(metrics(full)) == {"efficiency", "clustering", "mean_strength"}


def test_rk4_matches_exponential_decay():
    f = lambda t, z: -z
    out = odeint_rk4(f, torch.ones(1, 1, 1), torch.tensor([1.0, 2.0]), 0.1)
    assert torch.allclose(out[0, :, 0, 0], torch.exp(-torch.tensor([1.0, 2.0])), atol=1e-5)


def test_model_forward_continuous_time_and_losses():
    cfg = ModelConfig()
    m = NeuroSyncNet(cfg, n_subjects=3)
    X = torch.randn(2, cfg.context, N, cfg.n_feats)
    A = torch.rand(2, cfg.context, N, N); A = (A + A.transpose(-1, -2)) / 2
    out = m(X, A, torch.tensor([0.5, 1.0, 3.7]))          # arbitrary real-valued horizons
    assert out["X"].shape == (2, 3, N, cfg.n_feats) and out["A"].shape == (2, 3, N, N)
    assert torch.allclose(out["A"], out["A"].transpose(-1, -2), atol=1e-5)
    X1, A1 = augment(X, A)
    loss = nt_xent(m.proj(m.graph_embedding(m.encode(X1, A1))), m.proj(m.graph_embedding(m.encode(X, A))), 0.2)
    loss.backward()
    assert torch.isfinite(loss)


def test_counterfactual_lesion_removes_couplings():
    cfg = ModelConfig()
    m = NeuroSyncNet(cfg, n_subjects=2)
    X = np.random.randn(cfg.context, N, cfg.n_feats).astype(np.float32)
    A = np.random.rand(cfg.context, N, N).astype(np.float32); A = (A + A.transpose(0, 2, 1)) / 2
    o = simulate(m, X, A, node=3, kind="lesion", horizon=2.0)
    Acf = o["A_counterfactual"]
    assert Acf[3, [i for i in range(N) if i != 3]].max() < 0.05
    assert len(o["t"]) == 8
