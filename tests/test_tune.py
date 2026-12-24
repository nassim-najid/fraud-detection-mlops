import numpy as np

from config import load_alert_threshold
from tune import select_threshold


def test_select_threshold_maximise_f1_sur_validation():
    y = np.array([0, 0, 0, 1, 1])
    proba = np.array([0.1, 0.2, 0.3, 0.9, 0.8])
    result = select_threshold(y, proba)
    assert 0.3 < result["threshold"] <= 0.8
    assert abs(result["val_f1"] - 1.0) < 1e-6
    assert result["val_precision"] == 1.0
    assert result["val_recall"] == 1.0


def test_load_alert_threshold_depuis_config():
    value = load_alert_threshold("config/alert_threshold.json")
    assert 0.0 < value <= 1.0
