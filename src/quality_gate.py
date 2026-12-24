#!/usr/bin/env python3
"""Contrôle qualité PR-AUC et promotion de l'alias @production dans MLflow."""
from __future__ import annotations

import argparse
import json
import os
import sys

import mlflow
from mlflow.tracking import MlflowClient

from train import DEFAULT_MODEL_NAME, DEFAULT_TRACKING_URI

DEFAULT_CONFIG = "config/quality_gate.json"


def load_threshold(path: str) -> float:
    with open(path, encoding="utf-8") as file:
        config = json.load(file)
    return float(config["min_pr_auc"])


def check(args: argparse.Namespace) -> int:
    threshold = args.min_pr_auc if args.min_pr_auc is not None else load_threshold(args.config)
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()

    run = client.get_run(args.run_id)
    pr_auc = float(run.data.metrics.get("pr_auc", 0.0))
    versions = client.search_model_versions(f"run_id='{args.run_id}'")
    if not versions:
        print(f"Aucune version enregistree pour le run {args.run_id}", file=sys.stderr)
        return 2
    version = versions[0].version

    if pr_auc < threshold:
        print(
            f"Quality gate REFUSE : PR-AUC={pr_auc:.4f} < seuil={threshold:.4f} "
            f"(version {version}, @production inchange)",
            file=sys.stderr,
        )
        return 2

    client.set_registered_model_alias(args.model_name, "production", version)
    print(
        f"Quality gate OK : PR-AUC={pr_auc:.4f} >= seuil={threshold:.4f} "
        f"-> {args.model_name}@{version} promu @production"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    parser.add_argument("--min-pr-auc", type=float, default=None)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    sys.exit(check(args))


if __name__ == "__main__":
    main()
