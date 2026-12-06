import argparse
import json
import logging
import os
import numpy as np
import yaml
import mlflow
from src.serving.common import tracking_uri as resolve_tracking_uri
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("Baselines")

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def run_baselines(config: dict) -> dict:
    train_file = config["data"]["train_file"]
    val_file = config["data"]["val_file"]
    test_file = config["data"]["test_file"]
    mlflow_cfg = config.get("mlflow", {})
    tracking_uri = resolve_tracking_uri(config)
    experiment_name = mlflow_cfg.get("experiment_name", "NexusGuard-Adversarial-Defense")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    logger.info(f"Loading versioned processed splits for baseline benchmarking...")
    train_data = np.load(train_file, allow_pickle=True)
    val_data = np.load(val_file, allow_pickle=True)
    test_data = np.load(test_file, allow_pickle=True)

    X_train = train_data["images"].reshape(len(train_data["images"]), -1)
    y_train = train_data["labels"]
    X_val = val_data["images"].reshape(len(val_data["images"]), -1)
    y_val = val_data["labels"]
    X_test = test_data["images"].reshape(len(test_data["images"]), -1)
    y_test = test_data["labels"]

    train_meta = json.loads(str(train_data["metadata"]))

    results = {}

    # ==========================================
    # Baseline 1: Rule-Based / Majority Predictor
    # ==========================================
    logger.info("Running Baseline 1: Rule-based Majority Class Predictor...")
    with mlflow.start_run(run_name="Baseline-RuleBased-Majority"):
        mlflow.set_tag("model_type", "rule_based_baseline")
        mlflow.set_tag("pipeline_stage", "baseline_evaluation")
        mlflow.set_tag("split_type", "leakage_free_stratified")

        rule_model = DummyClassifier(strategy="most_frequent")
        rule_model.fit(X_train, y_train)

        val_pred = rule_model.predict(X_val)
        test_pred = rule_model.predict(X_test)

        val_acc = float(accuracy_score(y_val, val_pred))
        test_acc = float(accuracy_score(y_test, test_pred))
        test_f1 = float(f1_score(y_test, test_pred, average="weighted", zero_division=0))
        test_prec = float(precision_score(y_test, test_pred, average="weighted", zero_division=0))
        test_rec = float(recall_score(y_test, test_pred, average="weighted", zero_division=0))

        mlflow.log_params({
            "model_family": "rule_based",
            "strategy": "most_frequent",
            "train_samples": len(X_train),
            "test_samples": len(X_test),
            "random_seed": train_meta.get("random_seed", 42)
        })

        mlflow.log_metrics({
            "val_accuracy": val_acc,
            "test_accuracy": test_acc,
            "test_f1_weighted": test_f1,
            "test_precision_weighted": test_prec,
            "test_recall_weighted": test_rec
        })

        results["rule_based_majority"] = {
            "val_accuracy": round(val_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "test_f1": round(test_f1, 4)
        }
        logger.info(f"Rule-based Majority Baseline -> Test Acc: {test_acc:.4f}, Test F1: {test_f1:.4f}")

    # ==========================================
    # Baseline 2: Classical Machine Learning (Logistic Regression)
    # ==========================================
    logger.info("Running Baseline 2: Classical Logistic Regression Baseline...")
    with mlflow.start_run(run_name="Baseline-Classical-LogisticRegression"):
        mlflow.set_tag("model_type", "classical_ml_baseline")
        mlflow.set_tag("pipeline_stage", "baseline_evaluation")
        mlflow.set_tag("split_type", "leakage_free_stratified")

        max_iter = config.get("baseline", {}).get("classical_max_iter", 200)
        random_state = config.get("baseline", {}).get("random_state", 42)

        classical_model = LogisticRegression(max_iter=max_iter, random_state=random_state, solver="lbfgs")
        classical_model.fit(X_train, y_train)

        val_pred = classical_model.predict(X_val)
        test_pred = classical_model.predict(X_test)

        val_acc = float(accuracy_score(y_val, val_pred))
        test_acc = float(accuracy_score(y_test, test_pred))
        test_f1 = float(f1_score(y_test, test_pred, average="weighted", zero_division=0))
        test_prec = float(precision_score(y_test, test_pred, average="weighted", zero_division=0))
        test_rec = float(recall_score(y_test, test_pred, average="weighted", zero_division=0))

        mlflow.log_params({
            "model_family": "classical_linear",
            "algorithm": "LogisticRegression",
            "solver": "lbfgs",
            "max_iter": max_iter,
            "random_state": random_state,
            "train_samples": len(X_train),
            "test_samples": len(X_test)
        })

        mlflow.log_metrics({
            "val_accuracy": val_acc,
            "test_accuracy": test_acc,
            "test_f1_weighted": test_f1,
            "test_precision_weighted": test_prec,
            "test_recall_weighted": test_rec
        })

        results["classical_logistic_regression"] = {
            "val_accuracy": round(val_acc, 4),
            "test_accuracy": round(test_acc, 4),
            "test_f1": round(test_f1, 4)
        }
        logger.info(f"Classical Logistic Regression -> Test Acc: {test_acc:.4f}, Test F1: {test_f1:.4f}")

    # Export baseline metrics report
    report_path = "reports/baseline_metrics.json"
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Saved baseline metrics to {report_path}")

    return results

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NexusGuard Baseline Benchmarking")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_baselines(cfg)
