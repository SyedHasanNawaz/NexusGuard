"""PR release gate: evaluate a candidate and block on any benchmark regression.

Usage:
  python scripts/evaluate_gate.py --version 4
  python scripts/evaluate_gate.py --run-id <mlflow-run-id>
  python scripts/evaluate_gate.py --model-uri models:/NexusGuard-CNN-Robust/4
"""
import argparse
import json
import sys

import mlflow
import mlflow.pytorch

from src.serving.common import file_sha256, load_config, read_json
from src.serving.evaluation import compare_with_benchmark, evaluate_model
from src.serving.registry import ModelRegistry


def resolve_model(args, config):
    registry = ModelRegistry(config)
    if args.model_uri:
        return mlflow.pytorch.load_model(args.model_uri), args.model_uri, registry
    if args.latest:
        version = max(int(v.version) for v in registry.client.search_model_versions(
            f"name='{registry.name}'"))
        model, _ = registry.load_model(version=version)
        return model, f"version:{version}", registry
    if args.version:
        model, _ = registry.load_model(version=int(args.version))
        return model, f"version:{args.version}", registry
    if args.run_id:
        uri = f"runs:/{args.run_id}/model"
        return mlflow.pytorch.load_model(uri), uri, registry
    raise ValueError("Provide --version, --run-id or --model-uri")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--latest", action="store_true", help="Evaluate the newest registry version")
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--model-uri", default=None)
    parser.add_argument("--report", default="reports/eval_gate_report.json")
    args = parser.parse_args()

    cfg = load_config(args.config)
    bench_path = cfg["gates"]["benchmark_file"]
    benchmark = read_json(bench_path)
    if not benchmark:
        print(f"ERROR: benchmark missing at {bench_path}; run scripts/freeze_benchmark.py",
              file=sys.stderr)
        sys.exit(2)

    test_file = cfg["gates"]["frozen_test_file"]
    expected_hash = benchmark.get("frozen_test_sha256")
    actual_hash = file_sha256(test_file)
    if expected_hash and actual_hash != expected_hash:
        print(f"ERROR: frozen test set changed ({actual_hash} != {expected_hash}); gate blocked",
              file=sys.stderr)
        sys.exit(2)

    model, source, registry = resolve_model(args, cfg)
    candidate = evaluate_model(model, cfg, test_file=test_file)
    verdict = compare_with_benchmark(candidate, benchmark, cfg)
    report = {
        "candidate_source": source,
        "benchmark_version": benchmark.get("champion_version"),
        "frozen_test_sha256": actual_hash,
        "candidate_metrics": candidate,
        "benchmark_metrics": benchmark.get("metrics"),
        "verdict": verdict,
        "passed": verdict["passed"],
    }
    with open(args.report, "w") as f:
        json.dump(report, f, indent=2)

    print("=" * 72)
    print(f"NEXUSGUARD EVAL GATE — candidate: {source}")
    print("=" * 72)
    for name, check in verdict["checks"].items():
        status = "PASS" if check["passed"] else "FAIL"
        print(f"[{status}] {name}: {check}")
    print(f"Robustness score: candidate={verdict['candidate_score']} "
          f"benchmark={verdict['benchmark_score']}")
    print(f"GATE RESULT: {'PASSED' if verdict['passed'] else 'BLOCKED'}")
    sys.exit(0 if verdict["passed"] else 1)


if __name__ == "__main__":
    main()
