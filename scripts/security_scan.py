"""Local, deterministic source security scan for CI and pre-commit use.

Checks for hardcoded secrets and dangerous deserialization/eval patterns.
No network access, no telemetry, no dependencies beyond the standard library.
Exit 1 blocks the pipeline; exit 2 means the scan could not complete.
"""
import argparse
import json
import sys

from src.serving.security import scan_source


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--report", default="reports/security_scan.json")
    args = parser.parse_args()

    try:
        findings = scan_source(args.root)
    except Exception as exc:
        print(f"SCAN INCOMPLETE: {exc}", file=sys.stderr)
        sys.exit(2)

    with open(args.report, "w") as f:
        json.dump({"findings": findings, "count": len(findings)}, f, indent=2)

    for finding in findings:
        # Never echo full values; the evidence line is truncated and reviewed manually.
        print(f"[{finding['type']}] {finding['file']}:{finding['line']} — {finding['evidence']}")
    print(f"Security scan: {len(findings)} finding(s)")
    sys.exit(1 if findings else 0)


if __name__ == "__main__":
    main()
