"""Global configuration for NeuroSync."""
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data_cache"
ART_DIR = ROOT / "artifacts"
WEB_DATA = ROOT / "web" / "data"

# Standard 19-channel 10-20 montage (clinical EEG layout)
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8",
            "T7", "C3", "Cz", "C4", "T8",
            "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]

# Coarse anatomical region of each electrode (used in the UI + reports)
REGIONS = {
    "Fp1": "L prefrontal", "Fp2": "R prefrontal", "F7": "L inferior frontal", "F3": "L frontal",
    "Fz": "Midline frontal", "F4": "R frontal", "F8": "R inferior frontal", "T7": "L temporal",
    "C3": "L central (motor)", "Cz": "Midline central", "C4": "R central (motor)", "T8": "R temporal",
    "P7": "L temporo-parietal", "P3": "L parietal", "Pz": "Midline parietal", "P4": "R parietal",
    "P8": "R temporo-parietal", "O1": "L occipital", "O2": "R occipital",
}

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30), "gamma": (30, 45)}
PLV_BANDS = ["delta", "theta", "alpha", "beta"]


@dataclass
class PipelineConfig:
    sfreq: float = 160.0
    l_freq: float = 1.0
    h_freq: float = 45.0
    notch: float = 60.0              # PhysioNet EEGBCI was recorded in the US
    ica_components: int = 15
    win_sec: float = 2.0
    step_sec: float = 0.5


@dataclass
class ModelConfig:
    n_nodes: int = len(CHANNELS)
    n_feats: int = 8                 # 5 log band powers + 3 Hjorth/line-length
    hidden: int = 64
    heads: int = 4
    gnn_layers: int = 2
    tf_layers: int = 2
    context: int = 8                 # number of past graph snapshots fed to the model
    horizons: tuple = (1, 2, 4)      # forecast steps (x step_sec) used for training
    ode_step: float = 0.25           # RK4 step, in units of graph snapshots
    dropout: float = 0.1


@dataclass
class TrainConfig:
    train_subjects: list = field(default_factory=lambda: list(range(1, 9)))
    test_subjects: list = field(default_factory=lambda: [9, 10])
    runs: list = field(default_factory=lambda: [1, 2, 3])
    pretrain_epochs: int = 6
    finetune_epochs: int = 10
    batch_size: int = 64
    lr: float = 2e-3
    temperature: float = 0.2
    adv_weight: float = 0.1          # subject-adversarial weight (cross-subject invariance)
    seed: int = 7
