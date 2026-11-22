# Bearing Fault Detection — Two-Stage Pipeline

## Architecture


```
┌──────────────────────────────────────────────────────────────┐
│  DATA SOURCES                                                │
│                                                              │
│  train.mat  ──────────────────────────────────┐             │
│  (folders 1-7, 11)                            │             │
│                                               ▼             │
│                                   ┌───────────────────────┐ │
│                                   │  STAGE 1 TRAINING     │ │
│                                   │  TransformerAE        │ │
│                                   │  (Normal samples only)│ │
│                                   └──────────┬────────────┘ │
│                                              │ threshold    │
│  test.mat  ──────┬───────────────────────────┤             │
│  (folders 1-7,11)│                           │             │
│                  │                           ▼             │
│                  │                ┌──────────────────────┐  │
│                  │                │  STAGE 1 EVALUATION  │  │
│                  │                │  (all test samples)  │  │
│                  │                └──────────────────────┘  │
│                  │                                          │
│                  └─── stratified_split (75% / 25%) ────┐   │
│                              │                         │   │
│                              │ 75% (train)             │   │
│                              ▼                         │   │
│                  ┌───────────────────────┐             │   │
│                  │  STAGE 2 TRAINING     │             │   │
│                  │  Attention-Fusion CNN │             │   │
│                  │  (fault samples only) │             │   │
│                  └───────────────────────┘             │   │
│                                          25% (eval)    │   │
│                                               │        │   │
│                                               ▼        │   │
│                              ┌────────────────────────┐│   │
│                              │  PIPELINE INFERENCE    ││   │
│                              │                        ││   │
│                              │  sample                ││   │
│                              │    │                   ││   │
│                              │    ▼                   ││   │
│                              │  Stage 1 (AE)          ││   │
│                              │    │                   ││   │
│                              │  Normal? ──► label = 0 ││   │
│                              │    │                   ││   │
│                              │  Anomaly? ──► Stage 2  ││   │
│                              │               │        ││   │
│                              │               ▼        ││   │
│                              │         fault label    ││   │
│                              │         (1 / 2 / 3)    ││   │
│                              └────────────────────────┘│   │
└──────────────────────────────────────────────────────────────┘
```

## File Structure

| File | Role |
|------|------|
| `main.py` | **Entry point** — orchestrates the full pipeline |
| `testdataloader.py` | `load_train_dataset()`, `load_test_dataset()`, `stratified_split()` |
| `anomaly_stage.py` | Stage 1 wrapper: `train_anomaly_detector`, `run_anomaly_detection` |
| `classifier_stage.py` | Stage 2 wrapper: `train_classifier`, `run_classifier` |
| `anomaly_detector.py` | Standalone AE (also usable inside pipeline) |
| `model_and_train.py` | Standalone classifier (runs both stages end-to-end) |
| `pipeline_evaluate.py` | End-to-end metrics + 6-panel plot |
| `evaluate.py` | Classifier-only evaluation plots |
| `dataprocessor.py` | Signal preprocessing + physics feature extraction |

## How to Run

### Full Pipeline (recommended)
```bash
python main.py
```

### Standalone Anomaly Detector only
```bash
python anomaly_detector.py
```

### Standalone Classifier (runs both stages)
```bash
python model_and_train.py
```

## Data Protocol

| Dataset | Used for |
|---------|----------|
| `train.mat` | **Anomaly Detector training** (Normal samples only) |
| `test.mat` (full) | **Anomaly Detector evaluation** |
| `test.mat` (75%) | **Classifier training** (fault samples only) |
| `test.mat` (25%) | **Pipeline evaluation** (both stages) |

## Outputs

After `python main.py`:

```
outputs/
├── pipeline_results.png   — 6-panel end-to-end evaluation figure
└── pipeline_summary.txt   — full metric report

checkpoints/
├── anomaly_detector.pt    — AE checkpoint (reloaded on re-runs)
└── classifier.pt          — Classifier checkpoint (reloaded on re-runs)
```

## Data Setup

Update `BASE_DIR` in `testdataloader.py`:

```python
BASE_DIR = "C:/path/to/SCA bearing dataset"
```

Expected folder structure:
```
SCA bearing dataset/
├── 1/
│   ├── train.mat
│   └── test.mat
├── 2/ ... 7/
└── 11/
    ├── train.mat
    └── test.mat
```

## Label Mapping

| Label | Meaning |
|-------|---------|
| 0 | Normal (no fault) — assigned by Stage 1 |
| 1 | Inner race fault |
| 2 | Outer race fault |
| 3 | Ball fault |

## Requirements

```
torch
numpy
scipy
scikit-learn
matplotlib
```

```bash
pip install torch numpy scipy scikit-learn matplotlib
```
