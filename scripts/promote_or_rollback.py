"""Compare challenger against the champion benchmark and promote or roll back.

Promotion is only allowed when the challenger has no clean-test regression and
is materially better on the simulated drift.  Otherwise the champion alias is
left untouched (safe rollback) and a decision record is written.
"""
import argparse
import json

from src.serving.common import load_config, read_json, write_json
from src.serving.evaluation import compare_with_benchmark, evaluate_model
from src.serving.registry import ModelRegistry


def run(config: dict = None, challenger_version: int = None,
        drifted_file: str = None) -> dict:
    config = config or load_config()
    registry = ModelRegistry(config)
    champion_version = registry.champion_version()
    if challenger_version is None:
        challenger_version = max(
            int(v.version) for v in registry.client.search_model_versions(
                f"name='{registry.name}'"))

    champion, _ = registry.load_model(version=champion_version)
    challenger, _ = registry.load_model(version=int(challenger_version))
    frozen = config["gates"]["frozen_test_file"]
    drifted = drifted_file or config["drift"].get("drifted_dir", "data/drifted") + "/latest.npz"

    champ_clean = evaluate_model(champion, config, test_file=frozen)
    chall_clean = evaluate_model(challenger, config, test_file=frozen)
    champ_drift = evaluate_model(champion, config, test_file=drifted)
    chall_drift = evaluate_model(challenger, config, test_file=drifted)

    benchmark = read_json(config["gates"]["benchmark_file"])
    verdict = compare_with_benchmark(chall_clean, benchmark, config,
                                     drifted_metrics={
                                         "champion_accuracy": champ_drift["test_clean_accuracy"],
                                         "challenger_accuracy": chall_drift["test_clean_accuracy"],
                                     })

    decision = {
        "champion_version": champion_version,
        "challenger_version": int(challenger_version),
        "champion_clean_metrics": champ_clean,
        "challenger_clean_metrics": chall_clean,
        "champion_drifted_accuracy": champ_drift["test_clean_accuracy"],
        "challenger_drifted_accuracy": chall_drift["test_clean_accuracy"],
        "verdict": verdict,
        "action": "promote" if verdict["passed"] else "rollback",
        "reason": ("All gates passed; challenger promoted" if verdict["passed"]
                   else "Challenger failed one or more gates; champion retained"),
    }
    if verdict["passed"]:
        decision["promotion"] = registry.set_champion(challenger_version)
    write_json("reports/promotion_decision.json", decision)
    return decision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--drifted-file", default=None)
    args = parser.parse_args()
    print(json.dumps(run(load_config(args.config), args.version, args.drifted_file), indent=2))


if __name__ == "__main__":
    main()
