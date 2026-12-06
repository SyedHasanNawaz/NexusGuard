#!/usr/bin/env bash
set -e

echo "================================================================================"
echo "           NEXUSGUARD MLOPS PIPELINE: REPRODUCIBLE EXECUTION RUNNER             "
echo "================================================================================"

# Use virtualenv python if available, else system python3
if [ -d ".venv" ]; then
    PYTHON=".venv/bin/python3"
elif [ -n "$VIRTUAL_ENV" ]; then
    PYTHON="python3"
else
    PYTHON="python3"
fi

export MLFLOW_DISABLE_AGENT_HINT=1
export PYTHONPATH=.

echo "[Stage 1/6] Acquiring & Versioning Raw Dataset..."
$PYTHON src/data/download.py

echo "[Stage 2/6] Running Automated Schema & Data Quality Checks..."
$PYTHON src/data/validate.py --input data/raw/dataset.npz --report reports/validation_report.json

echo "[Stage 3/6] Generating Leakage-Free Stratified Partitions..."
$PYTHON src/data/split.py

echo "[Stage 4/6] Benchmarking Baselines (Rule-based & Classical ML) in MLflow..."
$PYTHON src/models/baselines.py

echo "[Stage 5/6] Training Primary CNN, Robustness Stress-Testing (FGSM/PGD) & Model Registry..."
$PYTHON src/models/train.py --set-champion

echo "--> Generating MLflow Run Logs and Visual Audit Summary..."
$PYTHON src/models/export_mlflow_report.py

echo "================================================================================"
echo "                         PIPELINE EXECUTION COMPLETE!                           "
echo "================================================================================"
cat reports/mlflow_run_logs.txt
echo "Summary visual report available at: reports/mlflow_summary.png"
