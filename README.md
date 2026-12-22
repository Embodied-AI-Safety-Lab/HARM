<div align="center">

# HARM: Hazard Analysis of Robot Motions

**Official Code & Reproducible Artifact (`AE45-r4`) for:**  
*When Humanoid Robots Break Asimov's First Law: Understanding Physical Risks in Third-Party Robot Action Marketplaces*  
**NDSS 2027**

[![Project Page](https://img.shields.io/badge/Project_Page-HARM_Homepage-0f5f4c?style=flat-square)](https://embodied-ai-safety-lab.github.io/harm-robot.github.io/)
[![Venue](https://img.shields.io/badge/Venue-NDSS_2027-1e293b?style=flat-square)](https://www.ndss-symposium.org/)
[![Code License: MIT](https://img.shields.io/badge/Code-MIT-blue?style=flat-square)](LICENSE)
[![Data License: CC BY 4.0](https://img.shields.io/badge/Data-CC_BY_4.0-green?style=flat-square)](LICENSES/CC-BY-4.0.txt)
[![CPU Only](https://img.shields.io/badge/Compute-CPU--Only_~90s-orange?style=flat-square)](#quick-start)

</div>

---

<p align="center">
  <img src="assets/overview.png" alt="HARM Three-Stage Auditing Pipeline" width="100%" />
</p>

## Overview

**HARM** is an offline physical-risk auditing framework for third-party humanoid robot action marketplaces. Even when every joint stays within manufacturer position and velocity limits and below a 4 m/s speed screen, coordinated whole-body motion can still produce bruising- or fracture-regime local impacts due to high directional effective mass.

This repository packages the **rights-cleared `AE45-r4` reproducible artifact** covering:
- **From-scratch end-to-end physics engine (`E0`, `--demo`, `--audit`)**: 50 Hz forward kinematics, geometric Jacobians, free-floating joint-space inertia, directional effective mass, and evidence-based grading on an author-created synthetic URDF and custom trajectories.
- **PC-manuscript recovery (`E11`)**: Table IV correlations & video region rankings (`1,842` ranks), Figure 4(a) localization (`29` targets), and Figure 4(b) cross-cue review costs (`73/115/156` of `580` phases).
- **Full revised marketplace-scale evaluation (`E1–E10`, `E12–E15`)**: `2,988` marketplace listings (`2,553` audited across 7 humanoid configurations), `69` actions / `210` real-robot executions, ridge calibration (`0.370` vs. `0.417` Direct FK / `0.560` MuJoCo), `23`-cap review budget curves, controlled & synthetic short-burst localization, compiled C DTW reclustering of all **`190,550` curves into `62,927` clusters**, and `81` automated verification checks.

> **Project Homepage:** Visit [https://embodied-ai-safety-lab.github.io/harm-robot.github.io/](https://embodied-ai-safety-lab.github.io/harm-robot.github.io/) for visual walkthroughs, interactive figure comparisons, and case studies (`Action 120`, `Action 4243`, `Action 111`).

---

## Requirements

- **Hardware:** Commodity x86-64 Linux desktop/laptop (or Apple Silicon macOS); **8 CPU cores, 16 GiB RAM, and 3 GB free disk** recommended (runs on fewer cores via `JOBS=1 bash evaluate.sh`). **No GPU, display, physical robot, sensors, or external accounts required.**
- **Software:** Bash, coreutils (`sha256sum` / `shasum`), a standard C compiler (`cc`, e.g., GCC/Clang with standard headers for `delta/dtw.c`), and **CPython 3.10** with `venv` and `pip`.
- **Locked dependencies (`requirements.lock`):** 7 standard binary wheels (`numpy==2.2.6`, `pandas==2.2.3`, `scipy==1.15.3`, `python-dateutil==2.9.0.post0`, `six==1.17.0`, `pytz==2025.2`, `tzdata==2025.2`). No network access is needed after installation.

---

## Quick Start

### Option A: Local Virtual Environment (~2–5 min setup, ~90 s full run)

```bash
git clone https://github.com/Embodied-AI-Safety-Lab/HARM.git
cd HARM

# 1. Verify file integrity
sha256sum -c SHA256SUMS              # on macOS: shasum -a 256 -c SHA256SUMS

# 2. Install locked Python dependencies into .venv/
PYTHON=python3.10 bash install.sh    # offline wheelhouse: see below

# 3. Fast end-to-end synthetic demo (~0.1 s)
bash run.sh --demo
# Expect: 260 region-phase candidates, peak speed 1.213 m/s, max_solver_delta ~ 2.55e-15, results/demo/peak.svg

# 4. Run full reproduction suite (E0–E15 + figures + verifiers + smoke/outcome tests)
bash evaluate.sh
```

### Option B: Docker Container (Zero Host Setup)

```bash
docker build -t harm-ae .
docker run --network none --rm harm-ae --demo
docker run --network none --rm --entrypoint bash harm-ae evaluate.sh
```

### Offline Wheel Installation (Optional)
If your evaluation environment has no network access, download the 7 wheels listed in `requirements.lock` into `./wheels/` beforehand and install via:
```bash
python3.10 -m venv .venv
.venv/bin/python -m pip install --no-index --find-links ./wheels --only-binary=:all: -r requirements.lock
```

---

## Reproducing Paper Claims (`E0–E15`)

`bash evaluate.sh` executes `tests/distribution.py`, `--demo`, `E0–E10` (`results/`), `E11–E15` (`delta/results/`), `verify.sh --scoped`, `delta/run.sh --verify`, `tests/smoke.py`, and `tests/outcomes.py`. To rerun individual experiments:

```bash
bash run.sh --experiment E1
bash delta/run.sh --experiment E11
bash run.sh --figures
bash verify.sh --scoped
bash delta/run.sh --verify
```

| Experiment | Paper Mapping | Key Verified Outputs |
|---|---|---|
| `E0`, `--demo` | End-to-end synthetic engine | 260 candidates, peak `1.213 m/s`, solver delta `2.55e-15`, `results/demo/peak.svg` |
| `E1` | Tables VII–VIII, Fig. 13 | Held-out MAE: **0.370** (HARM) vs. 0.417 (Direct FK) vs. 0.560 m/s (MuJoCo); 23/29 within 0.5 m/s |
| `E2` | Table X (Speed) | Held-out 4 m/s screen: 13/15 TP, 0/14 FP (93.1% accuracy) |
| `E3` | Table X, Fig. 4 | Co-located local P1 matches: **102/230** (HARM) vs. **26/230** (MuJoCo); 139/495 across 61 actions; 0/40 strict P2 |
| `E4` | Table X (Action-level P1) | 61 actions: **26 TP / 3 FP** (89.7% precision) vs. 25 TP / 8 FP for 4 m/s screen (62.5% fewer false alarms) |
| `E5` | Fig. 5(b), Fig. 10 | Speed pruning Top-10/100/260 -> 0 / 81 / 102 P1 matches; 66 Hidden Local Bursts |
| `E6`, `E14` | Tables V–VI, IX, XVIII | Compiles `delta/dtw.c`, reclusters all **190,550 curves -> 62,927 clusters** (0 diff); X2 Lite coverage **873** vs. 696 / 626.26 |
| `E7` | Figs. 6–9, Table XVII | **2,553/2,988** listings: **1,242** P1 T3 (48.65%), **94** P2 (3.68%), **1,241** P4; publisher permutation *p* = 0.961 |
| `E8` | Intro, Fig. 5(a), Appendix B | **65/190** joint-compliant listings at P1 T3; Action `120` (shin 3.143 m/s, 2.286 kg -> P1 T2 via R205); Actions `4243` & `111` |
| `E9` | Tables XI, XIII–XVI, XIX | Tolerance sensitivity (`1,429 / 1,613`), excluding Cormier et al. (`59`), IMU check (*r* = 0.946), slow gestures (`0/10` T2/T3) |
| `E10` | Appendix E | Multi-process local CPU timing benchmark on synthetic batches |
| `E11` | PC Table IV & PC Fig. 4 | Correlations `.872/.709`, `.932/.778`, `.674/.488`, `.339/.224`; 1,842 video ranks; Fig. 4(a) `20/20/19` & `29/26/28`; Fig. 4(b) `73/115/156` |
| `E12` | Fig. 4(b) budget curve | Reranks 3,212 source bins; 26.9% -> 47.3% raises dense coverage `3,731 -> 4,429/4,752` and P1 matches `91 -> 102/230` |
| `E13` | Fig. 4(a) bursts | 400-case archive (`459` vs. `6` of 600 at IoU >= 0.5) + independent 40-case synthetic control (`56/56` vs. `8/56`) |
| `E15` | Dynamics unit check | Closed-form 72-case free-floating / fixed-root / damped-stance inertia verification |

> **Note on unscoped verification:** Running `bash verify.sh` *without* `--scoped` intentionally exits with code `2` (`BLOCKED`) because three historical PC-only inputs (original Figure 4(b) 93.1% coverage labels, rebuttal-only 30-action D2 list, and sealed window waveforms) are not distributed. Use `bash verify.sh --scoped` and `bash delta/run.sh --verify` (both called automatically by `bash evaluate.sh`).

---

## Custom Trajectory Auditing (`--audit`)

Audit any custom joint trajectory CSV (strictly increasing timestamps `>= 0.40 s`, fixed joint column order matching `examples/demo.csv`):

```bash
bash run.sh --audit   --trajectory examples/demo.csv   --model models/example.json   --out results/custom
```
Outputs are written to `results/custom/custom/` (`events.csv`, `limits.csv`, `peak.svg`, `run.json`).

---

## Repository Layout

```text
HARM/
├── evaluate.sh          # One-command full reproduction & verification (E0–E15)
├── install.sh           # Locked Python venv installer (requirements.lock)
├── run.sh / verify.sh   # Main CLI launcher & scoped verifier (E0–E10)
├── Dockerfile           # Containerized Python 3.10 + GCC environment
├── harm/                # Core kinematics, dynamics, grading & experiment code (MIT)
├── delta/               # Extension E11–E15 (PC recovery, budget rerank, dtw.c) (MIT/CC BY 4.0)
├── models/ & examples/  # Author-created synthetic humanoid model & demo trajectory (MIT)
├── data/ & expected/    # Rights-cleared derived inputs & validation references (CC BY 4.0)
├── tests/               # Distribution integrity, perturbation smoke & outcome cross-checks
├── CLAIMS.md            # Detailed paper claim-to-output mapping
├── DATA_AVAILABILITY.md # Complete input data dictionary & exclusion boundaries
├── FILE_LICENSES.csv    # Per-file license assignment (MIT / CC-BY-4.0)
└── SHA256SUMS           # Cryptographic checksums for all distributed files
```

---

## Data Availability, Licensing & Safety Notice

- **Licensing:** Original code, scripts, documentation, and synthetic fixtures are licensed under the **MIT License**; cleared derived research inputs and validation references are licensed under **CC BY 4.0** (see [`LICENSE`](LICENSE), [`FILE_LICENSES.csv`](FILE_LICENSES.csv), and [`THIRD_PARTY.md`](THIRD_PARTY.md)).
- **Exclusions:** No proprietary robot URDFs, commercial trajectory payloads, marketplace videos, raw sensor logs, or full ISO standard tables are distributed. See [`DATA_AVAILABILITY.md`](DATA_AVAILABILITY.md) and [`SOURCES.csv`](SOURCES.csv).
- **Safety & Scope:** This artifact performs offline numerical analysis only and never sends commands to physical robots. Conditional review tiers (`T0–T3 / U`) denote matches against prior biomechanical evidence under stated contact assumptions, not deterministic injury probabilities.

---

## Citation

```bibtex
@inproceedings{harm2027ndss,
  title     = {When Humanoid Robots Break Asimov's First Law: Understanding Physical Risks in Third-Party Robot Action Marketplaces},
  author    = {HARM Contributors},
  booktitle = {Proceedings of the Network and Distributed System Security Symposium (NDSS)},
  year      = {2027}
}
```
