# NeuroSync — Interview prep

## 60-second pitch
"EEG is cheap and everywhere, but reading it is the bottleneck. Neurologists are scarce, readers disagree,
and EEG over-reading drives a big share of epilepsy misdiagnosis. Today's AI tools are mostly black-box
seizure detectors that look at channels one by one. I built NeuroSync, an EEG-only *digital twin* of a
person's brain network. It turns raw EEG into dynamic connectivity graphs and learns how those graphs evolve
in continuous time with a GNN + Transformer + Neural ODE. It flags *and localises* moments where the brain
does something its twin didn't expect, and lets you ask 'what if this region were lesioned or stimulated?'.
It's all shown on a real-time 3D brain. I trained it on real PhysioNet EEG and tested it on subjects it had
never seen, with ground-truth seizures injected so the evaluation is exact."

## Likely questions & crisp answers

**Why graphs instead of a CNN over channels?**
The brain is a network: seizures, cognition and disease show up as changes in *coupling* between regions,
not only as power in one channel. A graph makes electrode geometry and connectivity first-class, it's
permutation-aware, and it's interpretable per node and per edge.

**Why phase-locking value (PLV) for edges?**
PLV measures phase synchrony independent of amplitude, so it captures coordination rather than just
loudness. It's standard in EEG connectivity, cheap, and bounded in [0,1]. Caveat: volume conduction inflates
nearby-channel PLV. Next steps would be wPLI / imaginary coherence or source-space connectivity.

**Why a Neural ODE?**
Brain dynamics are continuous. The ODE lets the twin predict at *any* real-valued horizon (0.37 s, 3.7 s),
handle irregular sampling, and roll forward under interventions. The counterfactual lab is just "change A or
add a drive u, re-integrate". I wrote a fixed-step RK4 solver so there's no external dependency, and it's
unit-tested against exp(−t).

**What does contrastive pre-training buy you?**
Subjects differ a lot (skull, cap fit, alpha frequency). NT-Xent over augmented views (channel dropout,
edge dropout, amplitude shifts, noise) teaches embeddings that are invariant to nuisance variation. A
gradient-reversal subject discriminator pushes them further toward subject invariance. You can watch its
accuracy fall during pre-training. The ablation (with vs. without pre-training) is reported on held-out
subjects.

**How do you evaluate anomaly detection without seizure data?**
I injected realistic focal-onset spike-and-wave seizures (≈3 Hz, focal start, distance-based propagation,
amplitude ramp) into *real* background EEG of held-out subjects. That gives exact onset, duration and focus,
so I can measure AUROC, detection latency and localisation. I also swept seizure amplitude to see where
methods break, and compared against classical band-power and connectivity baselines.
Limitation to state honestly: synthetic seizures aren't real seizures. The next step is CHB-MIT / TUH
Seizure Corpus.

**Your twin-surprise score alone is weaker than baselines on one subject. Why?**
Forecast error measures *change*. Once a seizure becomes the new steady state, the twin predicts it well
and the surprise drops. That's why NeuroSync fuses three per-region signals: dynamic surprise (vs the twin),
state deviation (vs the personal baseline) and network deviation. The fused per-region map is what does
localisation.

**What's "personal calibration"?**
Features and anomaly scores are z-scored against each person's own first minute. That turns "is this
abnormal for humans?" into "is this abnormal for *you*?", and it's a big part of cross-subject robustness.

**How would this become a product?**
As triage for EEG review queues (rank recordings and timestamps, highlight regions), and as a neuromodulation
research sandbox. Regulatory path: decision support, not diagnosis (compare Ceribell's FDA 510(k) route).

**Scalability / deployment?**
CPU-only, ~0.2 M parameters, real-time on a laptop. FastAPI serves live counterfactuals, and the dashboard
also works fully static from precomputed JSON.

## Things to say you'd do next
- Real seizure corpora (CHB-MIT, TUH), more subjects, and leave-one-subject-out CV
- wPLI / source-space connectivity, learned adjacency
- Adaptive ODE solvers (dopri5) and uncertainty (ensembles / latent SDE)
- Streaming inference from an LSL / OpenBCI device
- Clinician study on whether the localisation maps speed up review
