import os
import pytest
import numpy as np
import yaml
from src.data.validate import validate_dataset

@pytest.fixture
def dummy_config(tmp_path):
    cfg = {
        "validation": {
            "min_samples": 50,
            "expected_channels": 1,
            "expected_height": 28,
            "expected_width": 28,
            "pixel_min": 0.0,
            "pixel_max": 1.0,
            "expected_classes": list(range(10))
        }
    }
    return cfg

def test_valid_dataset_passes(tmp_path, dummy_config):
    data_file = tmp_path / "valid.npz"
    report_file = tmp_path / "report.json"
    
    # 100 valid samples
    images = np.random.uniform(0.0, 1.0, (100, 1, 28, 28)).astype(np.float32)
    labels = np.array([i % 10 for i in range(100)], dtype=np.int64)
    np.savez(data_file, images=images, labels=labels)

    passed = validate_dataset(str(data_file), dummy_config, str(report_file))
    assert passed is True
    assert os.path.exists(report_file)

def test_corrupted_nan_fails(tmp_path, dummy_config):
    data_file = tmp_path / "corrupted_nan.npz"
    report_file = tmp_path / "report_nan.json"
    
    images = np.random.uniform(0.0, 1.0, (100, 1, 28, 28)).astype(np.float32)
    images[5, 0, 10, 10] = np.nan # Corrupt single pixel
    labels = np.array([i % 10 for i in range(100)], dtype=np.int64)
    np.savez(data_file, images=images, labels=labels)

    passed = validate_dataset(str(data_file), dummy_config, str(report_file))
    assert passed is False

def test_shape_mismatch_fails(tmp_path, dummy_config):
    data_file = tmp_path / "wrong_shape.npz"
    report_file = tmp_path / "report_shape.json"
    
    images = np.random.uniform(0.0, 1.0, (100, 3, 32, 32)).astype(np.float32) # CIFAR shape instead of MNIST
    labels = np.array([i % 10 for i in range(100)], dtype=np.int64)
    np.savez(data_file, images=images, labels=labels)

    passed = validate_dataset(str(data_file), dummy_config, str(report_file))
    assert passed is False
