"""Freeze the production benchmark from the current champion model.

Run this only when a new champion is deliberately promoted.  The eval gate
compares every PR candidate against the resulting file.
"""
import argparse
import json
import os
import sys

from src.serving.common import file_sha256, load_config, write_json
from src.serving.evaluation import composite_score, evaluate_model
from src.serving.registry import ModelRegistry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--output", default=None, help="Override benchmark output path")
    args = parser.parse_args()

    cfg = load_config(args.config)
    bench_path = args.output or cfg["gates"]["benchmark_file"]
    test_file = cfg["gates"]["frozen_test_file"]
    registry = ModelRegistry(cfg)
    version = registry.champion_version()
    if version is None:
        print("ERROR: no champion alias set in the registry", file=sys.stderr)
        sys.exit(1)

    model, version = registry.load_model()
    metrics = evaluate_model(model, cfg, test_file=test_file)
    benchmark = {
        "model_name": registry.name,
        "champion_version": version,
        "frozen_test_file": test_file,
        "frozen_test_sha256": file_sha256(test_file),
        "metrics": metrics,
        "robustness_score": composite_score(metrics, cfg),
        "note": "Frozen production benchmark. Any candidate regression blocks the PR gate.",
    }
    os.makedirs(os.path.dirname(bench_path), exist_ok=True)
    write_json(bench_path, benchmark)
    print(json.dumps(benchmark, indent=2))


if __name__ == "__main__":
    main()
