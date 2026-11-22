import argparse
import hashlib
import json
import logging
import os
import numpy as np
import yaml
from sklearn.model_selection import train_test_split

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("DataSplit")

def load_config(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path, "r") as f:
        return yaml.safe_load(f)

def compute_sample_hashes(images: np.ndarray) -> set:
    hashes = set()
    for i in range(len(images)):
        h = hashlib.sha256(images[i].tobytes()).hexdigest()
        hashes.add(h)
    return hashes

def create_leakage_free_splits(config: dict) -> dict:
    raw_file = config["data"]["raw_file"]
    processed_dir = config["data"]["processed_dir"]
    train_file = config["data"]["train_file"]
    val_file = config["data"]["val_file"]
    test_file = config["data"]["test_file"]

    os.makedirs(processed_dir, exist_ok=True)

    logger.info(f"Loading verified raw dataset from {raw_file}...")
    raw_data = np.load(raw_file, allow_pickle=True)
    images = raw_data["images"]
    labels = raw_data["labels"]

    split_cfg = config.get("split", {})
    train_ratio = split_cfg.get("train_ratio", 0.70)
    val_ratio = split_cfg.get("val_ratio", 0.15)
    test_ratio = split_cfg.get("test_ratio", 0.15)
    seed = split_cfg.get("random_seed", 42)
    stratify_flag = split_cfg.get("stratify", True)

    total_samples = len(images)
    logger.info(f"Splitting {total_samples} samples into Train: {train_ratio*100:.0f}%, Val: {val_ratio*100:.0f}%, Test: {test_ratio*100:.0f}%")

    # Step 1: Split into train and temp (val + test)
    temp_ratio = val_ratio + test_ratio
    strat_labels = labels if stratify_flag else None
    
    X_train_raw, X_temp_raw, y_train, y_temp = train_test_split(
        images, labels,
        test_size=temp_ratio,
        random_state=seed,
        stratify=strat_labels
    )

    # Step 2: Split temp into val and test
    relative_test_ratio = test_ratio / temp_ratio
    strat_temp = y_temp if stratify_flag else None
    
    X_val_raw, X_test_raw, y_val, y_test = train_test_split(
        X_temp_raw, y_temp,
        test_size=relative_test_ratio,
        random_state=seed,
        stratify=strat_temp
    )

    # Step 3: Enforce strict data isolation - compute statistics ONLY on training set
    logger.info("Enforcing zero data leakage: computing normalization statistics strictly on Train split...")
    train_mean = float(np.mean(X_train_raw))
    train_std = float(np.std(X_train_raw))
    if train_std < 1e-7:
        train_std = 1.0

    logger.info(f"Derived Train statistics: mean={train_mean:.5f}, std={train_std:.5f}")

    # Standardize splits using train statistics only
    X_train = (X_train_raw - train_mean) / train_std
    X_val = (X_val_raw - train_mean) / train_std
    X_test = (X_test_raw - train_mean) / train_std

    # Step 4: Strict Disjoint Set Verification (Zero Leakage Check)
    logger.info("Auditing split hash integrity to verify zero sample overlap across partitions...")
    train_hashes = compute_sample_hashes(X_train_raw)
    val_hashes = compute_sample_hashes(X_val_raw)
    test_hashes = compute_sample_hashes(X_test_raw)

    train_val_overlap = len(train_hashes.intersection(val_hashes))
    train_test_overlap = len(train_hashes.intersection(test_hashes))
    val_test_overlap = len(val_hashes.intersection(test_hashes))

    if train_val_overlap > 0 or train_test_overlap > 0 or val_test_overlap > 0:
        raise ValueError(
            f"DATA LEAKAGE DETECTED! Overlapping samples: Train-Val={train_val_overlap}, "
            f"Train-Test={train_test_overlap}, Val-Test={val_test_overlap}"
        )
    logger.info("Leakage check PASSED: Verified 0 overlapping samples across all partitions.")

    # Step 5: Save versioned splits
    split_meta = {
        "random_seed": seed,
        "stratified": stratify_flag,
        "train_mean": train_mean,
        "train_std": train_std,
        "train_count": len(X_train),
        "val_count": len(X_val),
        "test_count": len(X_test),
        "pixel_min_normalized": float(X_train.min()),
        "pixel_max_normalized": float(X_train.max())
    }

    np.savez_compressed(train_file, images=X_train, labels=y_train, raw_images=X_train_raw, metadata=json.dumps(split_meta))
    np.savez_compressed(val_file, images=X_val, labels=y_val, raw_images=X_val_raw, metadata=json.dumps(split_meta))
    np.savez_compressed(test_file, images=X_test, labels=y_test, raw_images=X_test_raw, metadata=json.dumps(split_meta))

    logger.info(f"Successfully saved partitions:\n  Train: {train_file} ({len(X_train)} samples)\n  Val:   {val_file} ({len(X_val)} samples)\n  Test:  {test_file} ({len(X_test)} samples)")
    return split_meta

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NexusGuard Leakage-Free Data Splitting")
    parser.add_argument("--config", default="configs/config.yaml", help="Path to config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    create_leakage_free_splits(cfg)
