import argparse
import json
import logging
import os
import sys
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DataValidation")

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def validate_dataset(filepath: str, config: dict, report_path: str = "reports/validation_report.json") -> bool:
    logger.info(f"Initiating automated schema & data quality checks on: {filepath}")
    
    val_cfg = config.get("validation", {})
    expected_classes = set(val_cfg.get("expected_classes", list(range(10))))
    min_samples = val_cfg.get("min_samples", 1000)
    pixel_min = val_cfg.get("pixel_min", 0.0)
    pixel_max = val_cfg.get("pixel_max", 1.0)
    exp_c = val_cfg.get("expected_channels", 1)
    exp_h = val_cfg.get("expected_height", 28)
    exp_w = val_cfg.get("expected_width", 28)

    report = {
        "target_file": filepath,
        "checks": {},
        "summary": {},
        "passed": True
    }

    def record_check(name: str, passed: bool, message: str, details: dict = None):
        report["checks"][name] = {
            "passed": passed,
            "message": message,
            "details": details or {}
        }
        if not passed:
            report["passed"] = False
            logger.error(f"[CHECK FAILED] {name}: {message}")
        else:
            logger.info(f"[CHECK PASSED] {name}: {message}")

    # Check 1: File existence
    if not os.path.exists(filepath):
        record_check("file_existence", False, f"Target data file not found at {filepath}")
        _save_report(report, report_path)
        return False
    record_check("file_existence", True, f"Target file found ({os.path.getsize(filepath)} bytes)")

    # Check 2: File integrity and valid NPZ format
    try:
        data = np.load(filepath, allow_pickle=True)
        if "images" not in data or "labels" not in data:
            record_check("archive_structure", False, "Missing required keys 'images' and/or 'labels'")
            _save_report(report, report_path)
            return False
        images = data["images"]
        labels = data["labels"]
        record_check("archive_structure", True, "Successfully unpacked valid npz archive keys 'images' and 'labels'")
    except Exception as e:
        record_check("archive_structure", False, f"Failed to parse NPZ archive (corrupted data): {str(e)}")
        _save_report(report, report_path)
        return False

    # Check 3: Sample count threshold
    num_samples = len(images)
    passed_samples = num_samples >= min_samples and len(labels) == num_samples
    record_check("sample_count", passed_samples, 
                 f"Sample count {num_samples} (minimum required: {min_samples})",
                 {"num_images": num_samples, "num_labels": len(labels)})

    # Check 4: Tensor Dimensionality & Shape invariants
    shape = images.shape
    expected_shape = (num_samples, exp_c, exp_h, exp_w)
    shape_matches = shape == expected_shape
    record_check("shape_schema", shape_matches,
                 f"Image tensor shape {shape} matches expected schema {expected_shape}",
                 {"actual_shape": list(shape), "expected_shape": list(expected_shape)})

    # Check 5: Missing / NaN / Inf values (Corruption check)
    nan_count = int(np.isnan(images).sum())
    inf_count = int(np.isinf(images).sum())
    label_nan = int(np.isnan(labels).sum())
    corruption_free = (nan_count == 0) and (inf_count == 0) and (label_nan == 0)
    record_check("missing_corrupted_values", corruption_free,
                 f"Missing/NaN/Inf counts: images_nan={nan_count}, images_inf={inf_count}, label_nan={label_nan}",
                 {"nan_count": nan_count, "inf_count": inf_count})

    # Check 6: Pixel value range [pixel_min, pixel_max]
    min_val = float(images.min()) if num_samples > 0 else 0.0
    max_val = float(images.max()) if num_samples > 0 else 0.0
    range_valid = (min_val >= pixel_min - 1e-5) and (max_val <= pixel_max + 1e-5)
    record_check("value_range", range_valid,
                 f"Pixel bounds [{min_val:.4f}, {max_val:.4f}] within allowed [{pixel_min}, {pixel_max}]",
                 {"min_val": min_val, "max_val": max_val})

    # Check 7: Label domain and classes
    unique_labels = set(np.unique(labels).tolist())
    invalid_labels = unique_labels - expected_classes
    labels_valid = len(invalid_labels) == 0 and len(unique_labels) == len(expected_classes)
    record_check("label_domain", labels_valid,
                 f"Observed classes {sorted(list(unique_labels))}. Invalid labels found: {list(invalid_labels)}",
                 {"classes_found": sorted(list(unique_labels)), "classes_expected": sorted(list(expected_classes))})

    # Check 8: Class balance & absence of mode collapse
    label_counts = {int(k): int(v) for k, v in zip(*np.unique(labels, return_counts=True))}
    min_class_count = min(label_counts.values()) if label_counts else 0
    max_class_count = max(label_counts.values()) if label_counts else 0
    imbalance_ratio = max_class_count / max(min_class_count, 1)
    balance_valid = imbalance_ratio <= 3.0
    record_check("class_balance", balance_valid,
                 f"Max/Min class imbalance ratio is {imbalance_ratio:.2f} (threshold: <= 3.0)",
                 {"class_counts": label_counts, "imbalance_ratio": round(imbalance_ratio, 2)})

    # Summary
    report["summary"] = {
        "num_samples": num_samples,
        "pixel_min": round(min_val, 4),
        "pixel_max": round(max_val, 4),
        "class_distribution": label_counts,
        "overall_status": "PASSED" if report["passed"] else "FAILED"
    }

    _save_report(report, report_path)
    return report["passed"]

def _save_report(report: dict, report_path: str):
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    logger.info(f"Saved validation audit report to {report_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NexusGuard Automated Data Validation")
    parser.add_argument("--input", default="data/raw/dataset.npz", help="Path to target dataset")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file")
    parser.add_argument("--report", default="reports/validation_report.json", help="Report destination")
    args = parser.parse_args()

    cfg = load_config(args.config)
    success = validate_dataset(args.input, cfg, args.report)
    if not success:
        logger.error("Dataset validation failed! Halting pipeline execution to prevent corrupted training.")
        sys.exit(1)
    logger.info("Dataset validation passed all quality and schema checks.")
