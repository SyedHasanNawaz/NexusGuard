"""Pin SHA-256 digests of trusted registry artifacts.

Run only for models you trust. The serving API and eval gate then fail closed
if an artifact's contents change (supply-chain / tamper detection).
"""
import argparse
import json

from src.serving.common import load_config, read_json, write_json
from src.serving.registry import ModelRegistry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/config.yaml")
    parser.add_argument("--version", type=int, default=None)
    parser.add_argument("--all", action="store_true", help="Pin every registered version")
    args = parser.parse_args()

    config = load_config(args.config)
    registry = ModelRegistry(config)
    pins = read_json("reports/model_integrity.json", {}) or {}
    versions = ([int(v.version) for v in registry.client.search_model_versions(
        f"name='{registry.name}'")] if args.all else
        [args.version or registry.champion_version()])

    for version in versions:
        if version is None:
            continue
        pins[str(version)] = registry.artifact_digest(version)
        print(f"pinned v{version}: {pins[str(version)]}")
    write_json("reports/model_integrity.json", pins)


if __name__ == "__main__":
    main()
