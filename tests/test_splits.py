import os
import json
import pytest
import numpy as np
from src.data.split import create_leakage_free_splits, compute_sample_hashes

def test_leakage_free_invariants(tmp_path):
    raw_file = tmp_path / "raw.npz"
    train_file = tmp_path / "train.npz"
    val_file = tmp_path / "val.npz"
    test_file = tmp_path / "test.npz"

    # Create dummy raw data
    np.random.seed(42)
    images = np.random.uniform(0.0, 1.0, (200, 1, 28, 28)).astype(np.float32)
    labels = np.array([i % 10 for i in range(200)], dtype=np.int64)
    np.savez(raw_file, images=images, labels=labels)

    config = {
        "data": {
            "raw_file": str(raw_file),
            "processed_dir": str(tmp_path),
            "train_file": str(train_file),
            "val_file": str(val_file),
            "test_file": str(test_file),
        },
        "split": {
            "train_ratio": 0.70,
            "val_ratio": 0.15,
            "test_ratio": 0.15,
            "random_seed": 42,
            "stratify": True
        }
    }

    meta = create_leakage_free_splits(config)
    
    assert os.path.exists(train_file)
    assert os.path.exists(val_file)
    assert os.path.exists(test_file)

    train_data = np.load(train_file)
    val_data = np.load(val_file)
    test_data = np.load(test_file)

    # 1. Total samples conserved
    assert len(train_data["images"]) + len(val_data["images"]) + len(test_data["images"]) == 200

    # 2. Hash sets strictly disjoint
    h_train = compute_sample_hashes(train_data["raw_images"])
    h_val = compute_sample_hashes(val_data["raw_images"])
    h_test = compute_sample_hashes(test_data["raw_images"])

    assert len(h_train.intersection(h_val)) == 0
    assert len(h_train.intersection(h_test)) == 0
    assert len(h_val.intersection(h_test)) == 0
