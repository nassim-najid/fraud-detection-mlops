#!/usr/bin/env python3
"""Détection de dérive des données avec Evidently.

Compare un lot courant à un jeu de référence (mêmes features que le modèle).
Produit un rapport HTML/JSON et retourne un code de sortie exploitable :
  - 0 : pas de dérive détectée
  - 2 : dérive détectée
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from evidently import Report
from evidently.presets import DataDriftPreset

from features import FEATURE_COLUMNS, build_features
from schema import validate_transactions

DEFAULT_DRIFT_SHARE = 0.10


def _to_jsonable(obj):
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating, np.integer)):
        return _to_jsonable(obj.item())
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if hasattr(obj, "isoformat"):
        return obj.isoformat()
    return obj


def _extract_drift(summary: dict) -> dict:
    """Extrait le nombre et la part de colonnes dérivées du résultat Evidently."""
    for result in summary.get("metric_results", {}).values():
        if result.get("display_name") == "Count of Drifted Columns":
            count = result.get("count", {}).get("value")
            share = result.get("share", {}).get("value")
            drift_share = (
                result.get("metric_value_location", {})
                .get("metric", {})
                .get("params", {})
                .get("drift_share", DEFAULT_DRIFT_SHARE)
            )
            return {
                "drifted_columns": int(count) if count is not None else None,
                "drifted_share": float(share) if share is not None else None,
                "drift_share_threshold": float(drift_share),
            }
    raise ValueError("résultat DriftedColumnsCount introuvable dans le rapport Evidently")


def run_drift(args: argparse.Namespace) -> dict:
    reference = validate_transactions(pd.read_csv(args.reference))
    current = validate_transactions(pd.read_csv(args.current))

    ref_features = build_features(reference)[FEATURE_COLUMNS]
    cur_features = build_features(current)[FEATURE_COLUMNS]

    report = Report([DataDriftPreset(drift_share=args.drift_share)])
    snapshot = report.run(cur_features, ref_features)

    report_dir = Path(args.report).parent
    report_dir.mkdir(parents=True, exist_ok=True)
    snapshot.save_html(args.report)

    summary = _to_jsonable(snapshot.dump_dict())
    json_path = args.json or str(Path(args.report).with_suffix(".json"))
    Path(json_path).write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    drift = _extract_drift(summary)
    drift["drift_detected"] = bool(
        drift["drifted_share"] is not None
        and drift["drifted_share"] >= drift["drift_share_threshold"]
    )
    drift["reference_rows"] = len(ref_features)
    drift["current_rows"] = len(cur_features)
    drift["report_html"] = args.report
    drift["report_json"] = json_path
    print(json.dumps(drift, indent=2, ensure_ascii=False))
    return drift


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", default="data/transactions.csv")
    parser.add_argument("--current", required=True, help="CSV du lot courant à comparer")
    parser.add_argument("--report", default="reports/drift.html")
    parser.add_argument("--json", default=None, help="chemin du résumé JSON (défaut: à côté du HTML)")
    parser.add_argument(
        "--drift-share",
        type=float,
        default=DEFAULT_DRIFT_SHARE,
        help="part minimale de colonnes dérivées pour déclarer une dérive (défaut: 0.10)",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = run_drift(args)
    raise SystemExit(2 if result["drift_detected"] else 0)


if __name__ == "__main__":
    main()
