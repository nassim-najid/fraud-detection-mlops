import numpy as np
import pandas as pd

from db import build_prediction_rows
from generate import generate_transactions


def test_build_prediction_rows_calcule_alertes_et_latence():
    pdf = generate_transactions(10, seed=42)
    now = pd.Timestamp("2026-06-01T12:00:00Z")
    pdf["timestamp"] = (now - pd.Timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    proba = np.array([0.9 if i < 3 else 0.1 for i in range(10)])

    rows, metrics = build_prediction_rows(pdf, proba, "2", alert_threshold=0.5, now=now)

    assert len(rows) == 10
    assert sum(row[8] for row in rows) == 3
    assert all(row[9] == "2" for row in rows)
    assert metrics[0] == 10
    assert metrics[1] == 3
    assert abs(metrics[2] - 1000.0) < 1e-6
    assert abs(metrics[3] - 1000.0) < 1e-6


def test_latence_negative_non_tronquee():
    pdf = generate_transactions(5, seed=42)
    now = pd.Timestamp("2026-06-01T12:00:00Z")
    pdf["timestamp"] = (now + pd.Timedelta(seconds=1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    proba = np.array([0.1] * 5)

    _, metrics = build_prediction_rows(pdf, proba, "2", alert_threshold=0.5, now=now)

    assert abs(metrics[2] - (-1000.0)) < 1e-6
    assert abs(metrics[3] - (-1000.0)) < 1e-6
