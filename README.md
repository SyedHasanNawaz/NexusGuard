# NexusGuard: Continuous Adversarial Robustness Monitoring & MLOps Pipeline

[![CI Pipeline](https://github.com/SyedHasanNawaz/NexusGuard/actions/workflows/pipeline.yml/badge.svg)](https://github.com/SyedHasanNawaz/NexusGuard/actions/workflows/pipeline.yml)
[![MLflow Tracking](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-0194E2?logo=mlflow)](https://mlflow.org/)
[![DVC Versioned](https://img.shields.io/badge/DVC-Data%20Lineage-945DD6?logo=dvc)](https://dvc.org/)
[![Docker Reproducible](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://www.docker.com/)

> **Course Project — MLOps (Fall 2026) | Group 7 (23i-0703)**  
> **Repository**: [https://github.com/SyedHasanNawaz/NexusGuard](https://github.com/SyedHasanNawaz/NexusGuard)
> **Live deployment**: [http://ec2-3-236-136-122.compute-1.amazonaws.com:8000](http://ec2-3-236-136-122.compute-1.amazonaws.com:8000)
> **Slide deck**: [Download PPTX](https://github.com/SyedHasanNawaz/NexusGuard/raw/main/docs/NexusGuard_Slide_Deck.pptx)

---

## 1. Executive Summary & Problem Formulation
Production machine learning models are vulnerable to adversarial perturbations (such as FGSM and PGD attacks) that cause high-confidence misclassifications despite inputs remaining visually imperceptible. Traditional MLOps workflows treat robustness as a static pre-deployment gate. **NexusGuard** establishes a security-first MLOps design paradigm by continuously monitoring adversarial vulnerability as an active operational health metric and enforcing closed-loop retraining.

Before provisioning frontend user interfaces or cloud autoscaling groups, this core machine learning pipeline proves that the core pipeline is **solvable**, **strictly leakage-free**, and **100% reproducible with a single command**.

---

## 2. Core MLOps Components

### A. Versioned Data & Automated Validation
- **DVC Tracking**: Raw (`data/raw/dataset.npz`) and processed partitions (`data/processed/`) are tracked via DVC. Lineage and exact artifact content hashes (MD5) are locked in [`dvc.lock`](dvc.lock) and declared in [`dvc.yaml`](dvc.yaml).
- **Automated Schema & Quality Checks**: Automated pre-training gate implemented in [`src/data/validate.py`](src/data/validate.py). Training cannot begin if:
  1. Any NaN, Inf, or corrupted pixel values are detected.
  2. Input tensor dimensionality does not match expected schema `[N, 1, 28, 28]`.
  3. Pixel values exceed valid normalization bounds `[0.0, 1.0]`.
  4. Out-of-bounds or invalid labels exist outside the domain `[0..9]`.
  5. Imbalance ratio exceeds threshold or dataset falls below minimum sample threshold ($N < 1000$).
- **Audit Artifact**: Produces structured JSON audit logs in [`reports/validation_report.json`](reports/validation_report.json).

### B. Leakage-Free Splits & Baseline Hierarchy
- **Strict Data Isolation**: Handled in [`src/data/split.py`](src/data/split.py).
  - Partitions: 70% Train (4,200 samples), 15% Validation (900 samples), 15% Test (900 samples).
  - **Zero Leakage Rule**: Normalization statistics ($\mu = 0.13151, \sigma = 0.30901$) are computed **strictly on the training partition** and applied downstream to validation and test sets.
  - **Disjoint Invariant Check**: Computes SHA-256 fingerprints across every individual sample in each partition and mathematically proves zero overlap ($\text{Train} \cap \text{Val} = \emptyset$, $\text{Train} \cap \text{Test} = \emptyset$, $\text{Val} \cap \text{Test} = \emptyset$).
- **Baseline Benchmarks** (logged to MLflow prior to deep learning model):
  1. **Rule-Based Majority Baseline**: Always predicts the majority class (`DummyClassifier(strategy='most_frequent')`).
  2. **Classical Machine Learning Baseline**: L2-regularized Multiclass Logistic Regression (`solver='lbfgs'`, 200 iterations).

### C. Experiment Tracking & MLflow Model Registry
All experiments, hyperparameters, dataset checksums, and metrics are tracked in **MLflow** (`sqlite:///mlflow.db`) under experiment `NexusGuard-Adversarial-Defense`:
- **Logged Hyperparameters**: Epochs (5), Batch Size (64), Learning Rate (0.001), Optimizer (Adam), Weight Decay (1e-4), Conv filters (16, 32), Dropout (0.25).
- **Adversarial Resilience Stress-Testing**: Every model run undergoes live adversarial attacks via IBM ART-style FGSM ($\epsilon = 0.25$) and iterative PGD ($\epsilon = 0.25, \alpha = 0.02, \text{iter} = 10$).
- **Model Registry Promotion**: The primary champion architecture (`NexusGuardCNN`) is registered as a versioned artifact in the **MLflow Model Registry** under name **`NexusGuard-CNN-Robust`** (`version 1`, `version 2`).

### D. Reproducible Execution
Anyone can clone this repository, run **one command**, and reproduce all registered metrics:
```bash
./run_pipeline.sh
```
Or via DVC:
```bash
dvc repro
```
Or inside an isolated Docker container:
```bash
docker build -t nexusguard .
docker run --rm nexusguard
```

---

## 3. Registered Metrics & Benchmark Comparison

| Model Pipeline Run | Model Type / Architecture | Val Accuracy | Test Clean Accuracy | Test F1-Score | FGSM Accuracy ($\epsilon=0.25$) | PGD Accuracy ($\epsilon=0.25$) | Inference Latency | MLflow Registry Status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline 1** | Rule-Based (Majority) | 11.22% | 11.11% | 0.0222 | N/A | N/A | < 0.01 ms | N/A |
| **Baseline 2** | Classical Logistic Regression | 88.56% | 88.89% | 0.8888 | N/A | N/A | 0.05 ms | N/A |
| **NexusGuard-CNN** | Deep ConvNet (Primary) | **96.67%** | **96.78%** | **0.9678** | **58.33%** | **30.22%** | **0.104 ms** | **Registered: `v1`, `v2` (READY)** |

> Visual audit plot and performance degradation curves are exported to [`reports/mlflow_summary.png`](reports/mlflow_summary.png).

---

## 4. Repository Structure

```
NexusGuard/
├── .dvc/                             # DVC configuration and internal metadata
│   ├── config                        # Local and remote DVC storage settings
│   └── .gitignore
├── .github/
│   └── workflows/
│       └── pipeline.yml              # Automated GitHub Actions CI/CD reproduction runner
├── configs/
│   ├── config.yaml                   # Central pipeline hyperparameters and split configs
│   └── schema.json                   # JSON schema constraints for pre-training validation
├── data/
│   ├── raw/                          # Raw dataset partition (tracked by DVC)
│   └── processed/                    # Leakage-free train/val/test splits (tracked by DVC)
├── models/
│   └── nexusguard_cnn_best.pt        # Serialized champion model weights
├── reports/
│   ├── validation_report.json        # Pre-training schema and quality audit
│   ├── baseline_metrics.json         # Majority & Logistic Regression scores
│   ├── model_metrics.json            # Deep learning and adversarial stress metrics
│   ├── mlflow_runs.csv               # Exported tabular MLflow experiment logs
│   ├── mlflow_runs.json              # Structured MLflow run records
│   ├── mlflow_run_logs.txt           # Formatted terminal audit trail
│   ├── registered_model.json         # MLflow Model Registry version metadata
│   └── mlflow_summary.png            # Visual comparison and attack resilience charts
├── src/
│   ├── data/
│   │   ├── download.py               # Deterministic dataset bootstrap
│   │   ├── validate.py               # Schema, corruption, and anomaly validator
│   │   └── split.py                  # Strict disjoint split generator
│   ├── attacks/
│   │   └── adversarial.py            # FGSM and PGD attack implementations
│   └── models/
│       ├── baselines.py              # Classical ML & Rule-based baselines
│       ├── cnn.py                    # Lightweight PyTorch CNN architecture
│       ├── train.py                  # MLflow tracking, training, and model registration
│       └── export_mlflow_report.py   # Registry querying and metric report export
├── tests/
│   ├── test_validation.py            # Unit tests for schema and corruption catches
│   └── test_splits.py                # Unit tests for zero sample leakage
├── Dockerfile                        # Containerized execution environment
├── .dockerignore
├── dvc.yaml                          # DVC multi-stage pipeline definition
├── dvc.lock                          # Cryptographic MD5 lockfile for reproducible data
├── requirements.txt                  # Pinned dependencies
├── run_pipeline.sh                   # One-command end-to-end execution script
└── README.md
```

---

## 5. Verification & Testing Instructions

### Step 1: Environment Setup
```bash
git clone https://github.com/SyedHasanNawaz/NexusGuard.git
cd NexusGuard

python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

### Step 2: Run Unit Tests
```bash
PYTHONPATH=. pytest tests/ -v
```

### Step 3: Run One-Command Pipeline
```bash
./run_pipeline.sh
```

### Step 4: Inspect MLflow UI (Optional)
```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```
Open `http://localhost:5000` in your browser to inspect runs, adversarial metrics, and the model artifact in the Model Registry.

---

## 6. Submission Deliverables Summary
- **GitHub Repository**: [https://github.com/SyedHasanNawaz/NexusGuard](https://github.com/SyedHasanNawaz/NexusGuard)
- **DVC Configuration Files**: [`.dvc/config`](.dvc/config), [`dvc.yaml`](dvc.yaml), [`dvc.lock`](dvc.lock)
- **Exported MLflow Runs & Registered Model Artifacts**:
  - Tabular Run Log: [`reports/mlflow_runs.csv`](reports/mlflow_runs.csv)
  - Registered Model JSON: [`reports/registered_model.json`](reports/registered_model.json)
  - Terminal Text Audit: [`reports/mlflow_run_logs.txt`](reports/mlflow_run_logs.txt)
  - Visual Evaluation Summary: [`reports/mlflow_summary.png`](reports/mlflow_summary.png)

---

## 7. Phase 2 — Production Serving, Eval Gates, Observability & Self-Healing

This section implements the final-submission requirements: a containerised inference
service with explanations, eval-gated CI/CD, live observability, and a closed-loop
retrain/compare/promote-or-rollback cycle.

### 7.1 Architecture

```
                ┌──────────────── UI (FastAPI static SPA) ────────────────┐
                │  Nexus card · prediction · SHAP · attack · self-healing │
                └──────────────────────┬──────────────────────────────────┘
                                       │
                    ┌──────────────────▼──────────────────┐
                    │  FastAPI  (api/main.py)             │
                    │  /predict /explain /attack /metrics │
                    │  /drift/check /demo/* /rollback     │
                    └───┬───────────┬──────────────┬──────┘
                        │           │              │
              ┌─────────▼──┐  ┌─────▼──────┐  ┌────▼─────────┐
              │  MLflow    │  │ Prometheus │  │ Drift engine │
              │  Registry  │  │ + Grafana  │  │ PSI+Evidently│
              └─────────┬──┘  └─────┬──────┘  └────┬─────────┘
                        │           │ alert         │
                        │   ┌───────▼──────┐        │
                        │   │ Alertmanager │        │
                        │   └───────┬──────┘        │
                        └───────────┼───────────────┘
                            closed loop: simulate drift → retrain challenger
                                       → gate → promote / rollback
```

### 7.2 Run everything locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .
./run_pipeline.sh                       # Phase 1 pipeline (reproducible base)
python scripts/freeze_benchmark.py      # freeze champion + test-set SHA-256
docker compose up --build -d            # API, MLflow, Prometheus, Grafana, Alertmanager
```

| Service | URL | Credentials |
| :--- | :--- | :--- |
| UI / API | `http://localhost:8000` | none locally |
| Prometheus | `http://localhost:9090` | none |
| Grafana | `http://localhost:3001` | `admin` / `admin` |
| MLflow | `http://localhost:5000` | none |

### 7.3 Serving API endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| GET | `/health`, `/model/info`, `/sample`, `/metrics` | Health, champion metadata, sample digit, Prometheus metrics |
| POST | `/predict`, `/predict/upload`, `/predict/batch` | Live predictions with 10-class confidence scores |
| POST | `/explain` | SHAP attribution map + confidence scores |
| POST | `/attack` | FGSM / PGD / CW attack with epsilon; before/after confidence |
| POST | `/drift/check` | Rolling PSI drift score and optional Evidently HTML report |
| POST | `/demo/simulate-drift` | Generate a versioned shifted batch and feed it through the live API |
| POST | `/demo/retrain` | Start the closed-loop challenger run (returns job id) |
| GET | `/demo/job/{id}` | Poll retraining progress |
| POST | `/alerts/drift` | Alertmanager webhook → closed loop |

Mutating endpoints require `X-API-Key` when `NEXUSGUARD_API_KEY` is set.

### 7.4 Eval gates (CI/CD)

- `.github/workflows/pr-gate.yml` runs on **every pull request**: unit tests → data validation →
  train PR candidate → `scripts/evaluate_gate.py --latest`. A regression exits non-zero and
  blocks the PR.
- `.github/workflows/release.yml` repeats the gate on `main` before build/scan/deploy.
- The gate verifies the **frozen test-set SHA-256** in `reports/production_benchmark.json`
  before evaluation, so modifying the test set also blocks release.
- Tolerances: clean accuracy/F1 ±0.5 pp, FGSM/PGD ±5 pp, latency ≤1.2× champion, plus a
  required drifted-accuracy improvement for promotion.
- Configure branch protection on `main` requiring the `eval-gate` check.

### 7.5 Observability

Prometheus scrapes request counts, latency histogram, errors, prediction distribution,
confidence, `nexusguard_drift_score`, active model version and retrain/promotion/rollback
counters. Grafana auto-provisions the **NexusGuard** dashboard. Alerts fire on drift
(`PSI ≥ 0.25` for 30s), high error rate, and p95 latency > 500 ms; Alertmanager posts to
`/alerts/drift` to start the self-healing loop.

### 7.6 Closed loop and safety

1. `scripts/simulate_drift.py` applies a shift to **validation** data (evaluation batch) and a
   separate **train** slice (augmentation batch) — the frozen test set is never trained on.
2. `scripts/retrain_challenger.py` trains a challenger on the augmented set and registers it.
3. `scripts/promote_or_rollback.py` evaluates both models on the frozen clean test and the
   drifted validation batch. Only a challenger with no material clean/robustness regression
   **and** ≥2 pp drift recovery receives the `champion` alias; otherwise the alias is left on
   the champion (safe rollback). Decisions are in `reports/promotion_decision.json`.
4. The API watches the alias and hot-reloads within 15 seconds; `/rollback` restores the
   previous champion from `reports/registry_history.json`.

See `reports/closed_loop_report.json` and `reports/promotion_decision.json` for the recorded
end-to-end run (challenger v5 improved drifted accuracy 0.8689 → 0.9444 and was promoted).

### 7.7 Security controls

- **HTTP hardening**: security headers (CSP, `X-Frame-Options: DENY`, `nosniff`,
  `Referrer-Policy`, HSTS, `Permissions-Policy`) and configurable CORS allowlist.
- **Rate limiting**: per-client sliding window (`security.rate_limit_per_minute`); health
  and metrics endpoints are exempt, excess requests get HTTP 429 + `Retry-After`.
- **Authentication**: constant-time `X-API-Key` check on all mutating endpoints; keys are
  never logged (only a short SHA-256 fingerprint in audit records).
- **Input validation**: Pydantic models enforce exactly 784 finite pixel values in range;
  uploads are size-capped, format-checked and protected against decompression bombs.
- **Adversarial-input detection**: `/security/scan` and every `/predict` response include a
  suspicion score based on prediction stability under feature squeezing (clean sample
  ≈0.004, PGD-attacked sample ≈0.75 → flagged).
- **Model integrity**: `scripts/pin_model_integrity.py` pins SHA-256 digests of registry
  artifacts in `reports/model_integrity.json`; serving and gates fail closed on tampering.
- **Audit trail**: append-only `reports/security_audit.log` records alerts, retraining,
  promotion/rollback, reloads and key fingerprints.
- **CI security gate**: `scripts/security_scan.py` scans the repo for hardcoded secrets and
  dangerous patterns (`eval`/`exec`, unsafe YAML/pickle), runs on every PR, and blocks on
  findings with no external network calls.
- Container runs as non-root with a healthcheck; the AWS release job includes secret and
  image scanning.

### 7.8 Demo storyboard

See [`docs/DEMO.md`](docs/DEMO.md) for the 5-minute sequence: live prediction, SHAP
explanation, attack simulation, drift alert, retraining trigger and model promotion.

AWS deployment (ECR/ECS/EFS + OIDC) is wired in `aws/ecs-task-definition.json` and
`release.yml`, but intentionally deferred until credentials are provided.
