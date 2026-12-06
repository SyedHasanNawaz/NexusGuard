import json
import logging
import os
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
import mlflow
from mlflow.tracking import MlflowClient
from src.serving.common import tracking_uri as resolve_tracking_uri

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("MLflowExporter")

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def export_mlflow_data(config: dict):
    mlflow_cfg = config.get("mlflow", {})
    tracking_uri = resolve_tracking_uri(config)
    experiment_name = mlflow_cfg.get("experiment_name", "NexusGuard-Adversarial-Defense")
    model_name = mlflow_cfg.get("registered_model_name", "NexusGuard-CNN-Robust")

    mlflow.set_tracking_uri(tracking_uri)
    client = MlflowClient(tracking_uri=tracking_uri)

    logger.info(f"Connecting to MLflow at {tracking_uri}...")
    experiment = client.get_experiment_by_name(experiment_name)
    if not experiment:
        logger.error(f"Experiment {experiment_name} not found!")
        return

    runs = client.search_runs(experiment_ids=[experiment.experiment_id], order_by=["start_time ASC"])
    logger.info(f"Retrieved {len(runs)} runs from experiment '{experiment_name}'.")

    runs_data = []
    for r in runs:
        run_dict = {
            "run_id": r.info.run_id,
            "run_name": r.data.tags.get("mlflow.runName", "Unnamed"),
            "status": r.info.status,
            "start_time": pd.to_datetime(r.info.start_time, unit="ms").strftime("%Y-%m-%d %H:%M:%S"),
            "model_type": r.data.tags.get("model_type", r.data.tags.get("architecture", "CNN")),
            "split_type": r.data.tags.get("split_type", "leakage_free_stratified"),
            "val_accuracy": r.data.metrics.get("val_accuracy", r.data.metrics.get("val_acc", None)),
            "test_accuracy": r.data.metrics.get("test_accuracy", r.data.metrics.get("test_clean_accuracy", None)),
            "test_f1": r.data.metrics.get("test_f1_weighted", r.data.metrics.get("test_clean_f1", None)),
            "test_fgsm_acc": r.data.metrics.get("test_fgsm_accuracy", None),
            "test_pgd_acc": r.data.metrics.get("test_pgd_accuracy", None),
            "fgsm_robustness_ratio": r.data.metrics.get("fgsm_robustness_ratio", None),
            "pgd_robustness_ratio": r.data.metrics.get("pgd_robustness_ratio", None),
            "latency_ms": r.data.metrics.get("latency_ms_per_sample", None),
        }
        runs_data.append(run_dict)

    df_runs = pd.DataFrame(runs_data)
    os.makedirs("reports", exist_ok=True)
    csv_path = "reports/mlflow_runs.csv"
    json_path = "reports/mlflow_runs.json"
    df_runs.to_csv(csv_path, index=False)
    with open(json_path, "w") as f:
        json.dump(runs_data, f, indent=2)
    logger.info(f"Saved run logs to {csv_path} and {json_path}")

    # Registered Models Query
    reg_models_data = []
    try:
        registered_models = client.search_model_versions(f"name='{model_name}'")
        for rm in registered_models:
            reg_models_data.append({
                "name": rm.name,
                "version": rm.version,
                "current_stage": rm.current_stage,
                "creation_timestamp": pd.to_datetime(rm.creation_timestamp, unit="ms").strftime("%Y-%m-%d %H:%M:%S"),
                "source": rm.source,
                "run_id": rm.run_id,
                "status": rm.status
            })
        with open("reports/registered_model.json", "w") as f:
            json.dump(reg_models_data, f, indent=2)
        logger.info(f"Saved Model Registry metadata to reports/registered_model.json")
    except Exception as e:
        logger.warning(f"Could not search registered model versions: {e}")

    # Generate Human-Readable Formatted Log Table
    log_text_path = "reports/mlflow_run_logs.txt"
    with open(log_text_path, "w") as f:
        f.write("=" * 90 + "\n")
        f.write(f"           NEXUSGUARD MLFLOW EXPERIMENT TRACKING & REGISTRY AUDIT\n")
        f.write("=" * 90 + "\n")
        f.write(f"Experiment Name: {experiment_name}\n")
        f.write(f"Tracking URI:    {tracking_uri}\n")
        f.write(f"Total Runs:      {len(runs)}\n")
        f.write("-" * 90 + "\n")
        for r in runs_data:
            f.write(f"Run Name:     {r['run_name']}\n")
            f.write(f"Run ID:       {r['run_id']}\n")
            f.write(f"Timestamp:    {r['start_time']}\n")
            f.write(f"Model Type:   {r['model_type']}\n")
            f.write(f"Val Accuracy: {r['val_accuracy']}\n")
            f.write(f"Test Clean Acc: {r['test_accuracy']}\n")
            if r['test_fgsm_acc'] is not None:
                f.write(f"FGSM Robustness Acc: {r['test_fgsm_acc']} (Ratio: {r['fgsm_robustness_ratio']})\n")
                f.write(f"PGD Robustness Acc:  {r['test_pgd_acc']} (Ratio: {r['pgd_robustness_ratio']})\n")
                f.write(f"Latency:             {r['latency_ms']} ms/sample\n")
            f.write("-" * 90 + "\n")
        f.write("\nREGISTERED MODEL INVENTORY:\n")
        f.write("-" * 90 + "\n")
        for rm in reg_models_data:
            f.write(f"Model Name: {rm['name']} | Version: {rm['version']} | Stage: {rm['current_stage']} | Status: {rm['status']}\n")
            f.write(f"Source Run ID: {rm['run_id']}\n")
        f.write("=" * 90 + "\n")
    logger.info(f"Saved text run logs to {log_text_path}")

    # Generate Visual Plot / Dashboard Screenshot Equivalent
    try:
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Plot 1: Baseline vs Primary Model Clean Accuracy
        names = df_runs["run_name"].tolist()
        accs = [acc if acc is not None else 0.0 for acc in df_runs["test_accuracy"]]
        colors = ["#9e9e9e", "#4285f4", "#0f9d58"]
        bars = axes[0].bar(names, accs, color=colors[:len(names)], width=0.5, edgecolor="black", alpha=0.85)
        axes[0].set_ylim(0.0, 1.05)
        axes[0].set_title("Model Clean Test Accuracy Comparison", fontsize=12, fontweight="bold")
        axes[0].set_ylabel("Accuracy", fontsize=11)
        axes[0].grid(axis="y", linestyle="--", alpha=0.6)
        for bar in bars:
            yval = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.3f}", ha="center", va="bottom", fontweight="bold")
        axes[0].tick_params(axis="x", rotation=15)

        # Plot 2: Primary CNN Adversarial Robustness Degradation Curve (Clean vs FGSM vs PGD)
        cnn_run = df_runs[df_runs["test_fgsm_acc"].notnull()]
        if not cnn_run.empty:
            cnn_row = cnn_run.iloc[0]
            attacks = ["Clean (Baseline)", "FGSM (eps=0.25)", "PGD (eps=0.25)"]
            acc_scores = [cnn_row["test_accuracy"], cnn_row["test_fgsm_acc"], cnn_row["test_pgd_acc"]]
            ratios = [1.0, cnn_row["fgsm_robustness_ratio"], cnn_row["pgd_robustness_ratio"]]

            x_indices = np.arange(len(attacks))
            line_bars = axes[1].bar(attacks, acc_scores, color=["#0f9d58", "#ea4335", "#d93025"], width=0.45, edgecolor="black", alpha=0.85)
            axes[1].set_ylim(0.0, 1.05)
            axes[1].set_title(f"NexusGuard Continuous Adversarial Resilience\nRegistered Artifact: {model_name}", fontsize=12, fontweight="bold")
            axes[1].set_ylabel("Accuracy under Attack", fontsize=11)
            axes[1].grid(axis="y", linestyle="--", alpha=0.6)
            for i, bar in enumerate(line_bars):
                yval = bar.get_height()
                axes[1].text(bar.get_x() + bar.get_width()/2.0, yval + 0.02, f"{yval:.3f}\n(Resil: {ratios[i]:.2f})", ha="center", va="bottom", fontweight="bold")
        else:
            axes[1].text(0.5, 0.5, "Primary CNN evaluation in progress", ha="center", va="center")

        plt.tight_layout()
        plot_path = "reports/mlflow_summary.png"
        plt.savefig(plot_path, dpi=200)
        plt.close()
        logger.info(f"Generated visual summary artifact: {plot_path}")
    except Exception as e:
        logger.warning(f"Could not render summary plot: {e}")

if __name__ == "__main__":
    cfg = load_config()
    export_mlflow_data(cfg)
