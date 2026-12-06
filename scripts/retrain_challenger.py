"""Closed-loop retraining: simulate drift -> train challenger -> gate -> promote/rollback."""
import argparse
import copy
import json
import time

from src.models.train import train_and_register_model
from src.serving.common import load_config, read_json, write_json
from src.serving.registry import ModelRegistry
from scripts.promote_or_rollback import run as promote_or_rollback
from scripts.simulate_drift import run as simulate_drift


def run(config: dict = None, shift_type: str = None, log=print) -> dict:
    config = config or load_config()
    log("[1/4] Checking drift batch...")
    drift_report = read_json("reports/drift_simulation.json")
    needs_sim = drift_report is None or not drift_report.get("batch_file")
    if needs_sim:
        drift_report = simulate_drift(config, shift_type or "gaussian_noise")
    drifted_file = drift_report["latest_batch"]
    training_batch = drift_report.get("train_batch", drifted_file)
    log(f"    drift eval batch: {drifted_file} (drop={drift_report.get('accuracy_drop')})")

    log("[2/4] Training challenger on augmented data...")
    train_cfg = copy.deepcopy(config)
    train_cfg.setdefault("training", {})["extra_data"] = training_batch
    stamp = time.strftime("%Y%m%d-%H%M%S")
    training_report = train_and_register_model(train_cfg, run_name=f"challenger-{stamp}",
                                               extra_tags={"candidate": "true"})
    registry = ModelRegistry(config)
    run_id = training_report["run_id"]
    versions = registry.client.search_model_versions(f"name='{registry.name}'")
    matches = [v for v in versions if v.run_id == run_id]
    challenger_version = int(matches[0].version) if matches else max(
        int(v.version) for v in versions)
    log(f"    challenger registered as v{challenger_version}")

    log("[3/4] Evaluating gates against frozen test + drifted batch...")
    decision = promote_or_rollback(config, challenger_version, drifted_file)
    log(f"    gates passed={decision['verdict']['passed']} action={decision['action']}")

    log("[4/4] Writing closed-loop report...")
    report = {
        "timestamp": stamp,
        "drift_report": drift_report,
        "challenger_version": challenger_version,
        "decision": decision,
    }
    write_json("reports/closed_loop_report.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--shift-type", default=None)
    args = parser.parse_args()
    print(json.dumps(run(load_config(args.config), args.shift_type), indent=2))


if __name__ == "__main__":
    main()
