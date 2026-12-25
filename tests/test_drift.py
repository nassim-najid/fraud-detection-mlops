import pandas as pd

from drift import _extract_drift
from generate import generate_transactions


def test_extract_drift_lit_le_compteur_evidently():
    summary = {
        "metric_results": {
            "m1": {
                "display_name": "Count of Drifted Columns",
                "count": {"value": 3.0},
                "share": {"value": 0.25},
                "metric_value_location": {"metric": {"params": {"drift_share": 0.5}}},
            }
        }
    }
    result = _extract_drift(summary)
    assert result["drifted_columns"] == 3
    assert result["drifted_share"] == 0.25
    assert result["drift_share_threshold"] == 0.5


def test_generation_drift_produit_pays_inconnus():
    ref = generate_transactions(200, seed=42, drift=False)
    cur = generate_transactions(200, seed=99, drift=True)
    assert set(ref["pays"]).issubset({"FR","DE","BE","CH","ES","IT","GB","US","NL","MA"})
    assert not set(cur["pays"]).issubset(set(ref["pays"]))
