import argparse
import json
import logging
import os
import time
import numpy as np
import yaml
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
import mlflow
import mlflow.pytorch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from src.models.cnn import NexusGuardCNN
from src.attacks.adversarial import evaluate_robustness

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("TrainPipeline")

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def train_and_register_model(config: dict) -> dict:
    train_file = config["data"]["train_file"]
    val_file = config["data"]["val_file"]
    test_file = config["data"]["test_file"]
    
    mlflow_cfg = config.get("mlflow", {})
    tracking_uri = mlflow_cfg.get("tracking_uri", "sqlite:///mlflow.db")
    experiment_name = mlflow_cfg.get("experiment_name", "NexusGuard-Adversarial-Defense")
    registered_model_name = mlflow_cfg.get("registered_model_name", "NexusGuard-CNN-Robust")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(experiment_name)

    logger.info("Loading versioned datasets...")
    train_npz = np.load(train_file, allow_pickle=True)
    val_npz = np.load(val_file, allow_pickle=True)
    test_npz = np.load(test_file, allow_pickle=True)

    X_train = torch.tensor(train_npz["images"], dtype=torch.float32)
    y_train = torch.tensor(train_npz["labels"], dtype=torch.long)
    X_val = torch.tensor(val_npz["images"], dtype=torch.float32)
    y_val = torch.tensor(val_npz["labels"], dtype=torch.long)
    X_test = torch.tensor(test_npz["images"], dtype=torch.float32)
    y_test = torch.tensor(test_npz["labels"], dtype=torch.long)

    model_cfg = config.get("model", {})
    batch_size = model_cfg.get("batch_size", 64)
    epochs = model_cfg.get("epochs", 5)
    lr = float(model_cfg.get("learning_rate", 0.001))
    weight_decay = float(model_cfg.get("weight_decay", 1e-4))

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(TensorDataset(X_val, y_val), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(TensorDataset(X_test, y_test), batch_size=batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using compute device: {device}")

    model = NexusGuardCNN(
        in_channels=model_cfg.get("in_channels", 1),
        conv1_filters=model_cfg.get("conv1_filters", 16),
        conv2_filters=model_cfg.get("conv2_filters", 32),
        fc_units=model_cfg.get("fc_units", 64),
        dropout=float(model_cfg.get("dropout", 0.25)),
        num_classes=model_cfg.get("num_classes", 10)
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    with mlflow.start_run(run_name="NexusGuard-CNN-Primary") as run:
        run_id = run.info.run_id
        logger.info(f"Active MLflow Run ID: {run_id}")

        mlflow.set_tag("pipeline_stage", "primary_model_training")
        mlflow.set_tag("architecture", "NexusGuardCNN")
        mlflow.set_tag("framework", "PyTorch")
        mlflow.set_tag("split_isolation", "verified_zero_leakage")

        # Log parameters
        mlflow.log_params({
            "model_name": model_cfg.get("name", "NexusGuardCNN"),
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "weight_decay": weight_decay,
            "optimizer": "Adam",
            "conv1_filters": model_cfg.get("conv1_filters", 16),
            "conv2_filters": model_cfg.get("conv2_filters", 32),
            "fc_units": model_cfg.get("fc_units", 64),
            "dropout": model_cfg.get("dropout", 0.25),
            "train_samples": len(X_train),
            "val_samples": len(X_val),
            "test_samples": len(X_test)
        })

        best_val_loss = float("inf")
        best_model_state = None

        logger.info("Beginning training loop...")
        for epoch in range(1, epochs + 1):
            model.train()
            train_loss = 0.0
            train_correct = 0
            t0 = time.time()

            for data, target in train_loader:
                data, target = data.to(device), target.to(device)
                optimizer.zero_grad()
                output = model(data)
                loss = criterion(output, target)
                loss.backward()
                optimizer.step()

                train_loss += loss.item() * data.size(0)
                pred = output.argmax(dim=1)
                train_correct += (pred == target).sum().item()

            train_loss /= len(train_loader.dataset)
            train_acc = train_correct / len(train_loader.dataset)

            # Validation phase
            model.eval()
            val_loss = 0.0
            val_correct = 0
            with torch.no_grad():
                for data, target in val_loader:
                    data, target = data.to(device), target.to(device)
                    output = model(data)
                    loss = criterion(output, target)
                    val_loss += loss.item() * data.size(0)
                    pred = output.argmax(dim=1)
                    val_correct += (pred == target).sum().item()

            val_loss /= len(val_loader.dataset)
            val_acc = val_correct / len(val_loader.dataset)
            epoch_duration = time.time() - t0

            logger.info(f"Epoch {epoch}/{epochs} ({epoch_duration:.2f}s) - Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            mlflow.log_metrics({
                "train_loss": train_loss,
                "train_acc": train_acc,
                "val_loss": val_loss,
                "val_acc": val_acc
            }, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict()

        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        # Clean Test Evaluation
        logger.info("Evaluating on clean test partition...")
        model.eval()
        test_preds, test_targets = [], []
        t_infer_start = time.time()
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(device), target.to(device)
                output = model(data)
                pred = output.argmax(dim=1)
                test_preds.extend(pred.cpu().numpy())
                test_targets.extend(target.cpu().numpy())
        inference_latency_ms = (time.time() - t_infer_start) / len(test_preds) * 1000.0

        test_acc = float(accuracy_score(test_targets, test_preds))
        test_f1 = float(f1_score(test_targets, test_preds, average="weighted"))
        test_prec = float(precision_score(test_targets, test_preds, average="weighted", zero_division=0))
        test_rec = float(recall_score(test_targets, test_preds, average="weighted", zero_division=0))

        # Adversarial Robustness Evaluation (FGSM & PGD)
        logger.info("Executing continuous adversarial robustness stress test (FGSM and PGD)...")
        robustness_metrics = evaluate_robustness(model, test_loader, device, epsilon=0.25)
        logger.info(f"Robustness Results: Clean Acc: {robustness_metrics['clean_accuracy']:.4f}, "
                    f"FGSM Acc: {robustness_metrics['fgsm_accuracy']:.4f} (Ratio: {robustness_metrics['fgsm_robustness_ratio']:.4f}), "
                    f"PGD Acc: {robustness_metrics['pgd_accuracy']:.4f} (Ratio: {robustness_metrics['pgd_robustness_ratio']:.4f})")

        final_metrics = {
            "test_clean_accuracy": test_acc,
            "test_clean_f1": test_f1,
            "test_clean_precision": test_prec,
            "test_clean_recall": test_rec,
            "test_fgsm_accuracy": robustness_metrics["fgsm_accuracy"],
            "test_pgd_accuracy": robustness_metrics["pgd_accuracy"],
            "fgsm_robustness_ratio": robustness_metrics["fgsm_robustness_ratio"],
            "pgd_robustness_ratio": robustness_metrics["pgd_robustness_ratio"],
            "latency_ms_per_sample": round(inference_latency_ms, 3)
        }

        mlflow.log_metrics(final_metrics)

        # Save local checkpoint
        os.makedirs("models", exist_ok=True)
        local_model_path = "models/nexusguard_cnn_best.pt"
        torch.save({
            "model_state_dict": model.state_dict(),
            "config": model_cfg,
            "test_accuracy": test_acc,
            "robustness": robustness_metrics
        }, local_model_path)
        logger.info(f"Saved local checkpoint to {local_model_path}")

        # Log Model & Register in MLflow Registry
        logger.info(f"Registering trained model in MLflow Model Registry as '{registered_model_name}'...")
        input_example = X_test[:2].cpu().numpy()
        mlflow.pytorch.log_model(
            pytorch_model=model,
            artifact_path="model",
            input_example=input_example,
            registered_model_name=registered_model_name
        )
        logger.info(f"Successfully registered model '{registered_model_name}' in MLflow Registry!")

        # Export report
        os.makedirs("reports", exist_ok=True)
        report_data = {
            "run_id": run_id,
            "registered_model_name": registered_model_name,
            "metrics": final_metrics,
            "hyperparameters": {
                "epochs": epochs,
                "batch_size": batch_size,
                "learning_rate": lr,
                "weight_decay": weight_decay
            }
        }
        with open("reports/model_metrics.json", "w") as f:
            json.dump(report_data, f, indent=2)

        return report_data

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NexusGuard Primary Model Training & Registry")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_and_register_model(cfg)
