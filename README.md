# NexusGuard: Continuous Adversarial Robustness Monitoring & MLOps Pipeline

[![CI Pipeline](https://github.com/SyedHasanNawaz/NexusGuard/actions/workflows/pipeline.yml/badge.svg)](https://github.com/SyedHasanNawaz/NexusGuard/actions/workflows/pipeline.yml)
[![MLflow Tracking](https://img.shields.io/badge/MLflow-Tracking%20%26%20Registry-0194E2?logo=mlflow)](https://mlflow.org/)
[![DVC Versioned](https://img.shields.io/badge/DVC-Data%20Lineage-945DD6?logo=dvc)](https://dvc.org/)
[![Docker Reproducible](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker)](https://www.docker.com/)

> **Course Project — MLOps (Fall 2026) | Group 7 (23i-0703)**  
> **Repository**: [https://github.com/SyedHasanNawaz/NexusGuard](https://github.com/SyedHasanNawaz/NexusGuard)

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
