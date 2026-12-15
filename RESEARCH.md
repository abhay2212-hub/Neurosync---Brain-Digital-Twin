# NeuroSync — Problem & Market Research

> Research done Dec 2026 for the NeuroSync project. Figures are cited to their source; market-research
> numbers vary widely by vendor and should be read as directional, not precise.

---

## 1. The problem in one paragraph

EEG is the cheapest, fastest, most portable window into the living brain — but the bottleneck is
**interpretation, not acquisition**. Recordings are reviewed by a shrinking pool of neurologists and
neurodiagnostic technologists, reading is subjective (low inter-rater agreement), over-reading drives
epilepsy misdiagnosis, and today's AI tools are mostly **narrow black-box seizure detectors** that
treat the 19+ channels as independent signals. Nobody gives clinicians a **personal, interpretable,
predictive model of how *this* patient's brain network behaves** — one you can scrub through in time,
ask "what's abnormal and *where*?", and query "what if this region were disconnected or stimulated?".
That is the gap NeuroSync targets.

---

## 2. Who is affected (problem → person)

| Who | What hurts today | How it triggers |
|---|---|---|
| **People with epilepsy (~50 M worldwide, ~80% in LMICs)** | Late or wrong diagnosis; treatment gap >75% in most low-income countries even though ~70% could be seizure-free with ~US$5/yr medicine | No specialist nearby to read EEG; long waits; misdiagnosis exposes non-epileptic patients to unneeded drugs |
| **Patients misdiagnosed with epilepsy** | 4.6–30% misdiagnosis across studies; in one cohort 25% misdiagnosed with **EEG over-reading a factor in 40%** | Benign variants/artifacts read as epileptiform; "history bias" |
| **Neurologists / epileptologists** | Hours of EEG per patient; low–moderate intra- and inter-rater reliability despite high confidence | Volume of continuous/ICU EEG outgrowing reader capacity |
| **Neurodiagnostic technologists** | Staffing as low as 50% at a major EMU (2021–22) during a national shortage | Burnout; coverage gaps nights/weekends |
| **ICU teams** | Non-convulsive seizures/status are invisible without EEG; delay = brain injury | Few hospitals have 24/7 EEG reading |
| **Neuroscience researchers** | Static, group-averaged connectivity; models don't transfer across subjects | Inter-subject variability; inconsistent benchmarks |
| **Neuromodulation / BCI developers** | Trial-and-error stimulation targeting; no per-patient simulator | No usable "digital twin" outside research labs |
| **Consumer neurotech users (Muse/Emotiv/OpenBCI)** | Wellness scores with little scientific grounding | Medical claims outrun evidence |

---

## 3. Market signal

- **EEG devices:** ~USD 1.53 B (2025) → ~USD 3.17 B by 2034; North America ~33% share. *(Fortune Business Insights)*
- **Neurodiagnostics overall:** USD 9–19 B in 2025 depending on definition. *(Grand View, Mordor, DelveInsight)*
- **Consumer neurotech:** 60% of neurotech firms are consumer-focused; 64% of them use EEG; consumer non-invasive BCI estimated ~USD 1.3 B (2025). *(Centre for Future Generations atlas; Marketintelo)*
- **Regulatory momentum:** FDA cleared Ceribell's Clarity seizure algorithm for pediatrics (Apr 2025), neonates (Nov 2025), and a delirium-monitoring solution (Dec 2025) — proof that AI-read EEG is clinically and commercially viable.
- **Digital twins:** EU *Neurotwin* builds personalized whole-brain models to optimise stimulation in silico; 2025 work built digital twins of 21 Alzheimer's patients for virtual tDCS targeting. Still research-stage — **no accessible, EEG-only, deep-learning twin exists.**

---

## 4. Current solutions & their gaps

| Solution | What it does well | Gap NeuroSync addresses |
|---|---|---|
| **Commercial seizure detectors** (Ceribell Clarity, Persyst-style trend software) | Validated, real-time seizure/status alerts | Binary detection on per-channel signals; no network view, no forecasting, no "what-if" |
| **Research GNNs** (dynamic-graph seizure models, e.g. EvoBrain; self-supervised GNNs) | Show graph structure helps (EvoBrain reports +23% AUROC over a dynamic GNN baseline) | Mostly offline benchmarks (CHB-MIT, TUH); opaque; a 2026 review names opacity "the most critical barrier to adoption" |
| **EEG foundation models** (LaBraM, BIOT, CBraMod…) | Large-scale pretraining | Benchmarks find frozen backbones transfer poorly; cross-subject generalization still weak; BIOT is seizure-only |
| **Whole-brain simulators** (The Virtual Brain, Neurotwin) | Biophysically grounded, support virtual stimulation | Need MRI/dMRI, expert tuning, heavy compute; not a real-time clinical tool |
| **Tele-EEG services** | Extend specialist reach | Still human-limited; don't solve throughput |
| **Consumer EEG apps** | Cheap, wearable | Weak science; no clinical-grade analytics |

### The white space
1. **Network-level, not channel-level** — model the brain as a *dynamic graph*.
2. **Predictive, not just descriptive** — forecast the next connectivity state in *continuous time* (Neural ODE), so anomalies = "the brain did something the twin didn't expect".
3. **Personal but transferable** — self-supervised contrastive pretraining + subject-adversarial training for cross-subject generalization, then per-patient calibration.
4. **Interpretable by construction** — anomaly scores decomposed per brain region and per band, mapped onto a 3D brain clinicians can see.
5. **Counterfactual** — "virtual lesion" / "virtual stimulation" of a region, rolled forward through the learned dynamics — a lightweight, EEG-only digital twin.
6. **Runs on a laptop CPU** — matters for LMICs and low-resource hospitals.

---

## 5. Positioning statement

> **NeuroSync** is an EEG-only *digital twin* of a patient's brain network: it turns raw multi-channel EEG
> into dynamic connectivity graphs, learns their continuous-time dynamics with a spatio-temporal
> GNN + Transformer + Neural ODE, flags and **localises** abnormal network behaviour, and lets
> clinicians and researchers run **what-if** simulations — all visualised live on an interactive 3D brain.

**Primary users:** epilepsy/neuro-ICU review triage, neuromodulation research, BCI/neuroscience labs.
**Not a medical device** — a research/decision-support prototype.

---

## 6. India-specific angle (talking point for interviews)

India carries one of the largest epilepsy burdens globally (commonly cited at ~10–12 M people) with a very
low neurologist-to-population ratio concentrated in metros — verify current figures before quoting. A CPU-only
triage tool that pre-screens EEG and highlights *where* to look directly targets that reader shortage.

---

## Sources
- WHO epilepsy fact sheet — https://www.who.int/news-room/fact-sheets/detail/epilepsy
- WHO 2022 brief on epilepsy treatment gap — https://www.who.int/news/item/12-12-2022-new-who-brief-sets-out-actions-needed-to-improve-lives-of-people-with-epilepsy
- Misdiagnosis in epilepsy (review) — https://pubmed.ncbi.nlm.nih.gov/18717721/
- How often are EEGs overread (MDedge) — https://mdedge.com/neurology/article/143586/epilepsy-seizures/how-often-are-eegs-overread
- EEG interpretation reliability — https://pubmed.ncbi.nlm.nih.gov/24531133/
- JHU EpiScalp — https://hub.jhu.edu/2025/01/22/episcalp-epilepsy-diagnosis/
- ACHE 2023 poster (Mayo EMU staffing) — https://ache.org/-/media/ache/learning-center/research/2023-poster-presentation-posters/poster-22.pdf
- Closing the EEG bottleneck — https://www.medicaldesignbriefs.com/component/content/article/54415-closing-the-eeg-bottleneck-how-ai-driven-eeg-signal-analysis-is-reshaping-neurological-diagnostics
- EEG devices market — https://www.fortunebusinessinsights.com/electroencephalography-devices-market-114798
- Neurodiagnostics market — https://www.grandviewresearch.com/industry-analysis/neurodiagnostics-market , https://www.mordorintelligence.com/industry-reports/neurodiagnostics-market
- Neurotech consumer market atlas — https://cfg.eu/neurotech-market-atlas/
- Ceribell pediatric clearance — https://www.massdevice.com/ceribell-earns-fda-nod-for-pediatric-seizure-detection-software/
- Ceribell neonatal clearance — https://www.nasdaq.com/press-release/ceribell-receives-fda-510k-clearance-use-clarity-algorithm-neonates-2025-11-24
- Ceribell delirium clearance — https://www.nasdaq.com/press-release/ceribell-receives-fda-510k-clearance-first-its-kind-delirium-monitoring-solution-2025
- EEG foundation model benchmarks — https://arxiv.org/pdf/2601.17883 , https://arxiv.org/html/2507.09882v2 , https://arxiv.org/pdf/2508.17742v2
- EvoBrain (dynamic GNN seizure) — https://www.arxiv.org/pdf/2509.15857
- Self-supervised GNN seizure analysis — https://arxiv.org/pdf/2104.08336
- Review: handcrafted features → functional edge learning — https://arxiv.org/pdf/2606.22258
- Neurotwin (EU) — https://cordis.europa.eu/article/id/461639-digital-twins-of-the-brain-to-improve-treatment-outcomes
- Personalized virtual brains from EEG (TU Delft) — https://repository.tudelft.nl/record/uuid:293c7d99-a71d-4d3c-9b4a-fb60e3aafd03
