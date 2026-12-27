#!/usr/bin/env python3
"""Contrôle qualité PR-AUC sur le test et promotion de @production dans MLflow.

La métrique de décision est définie dans config/quality_gate.json (test_pr_auc).
Le jeu de test n'est utilisé qu'ici, après le réglage Optuna et du seuil sur la validation.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import mlflow
from mlflow.tracking import MlflowClient

from train import DEFAULT_MODEL_NAME, DEFAULT_TRACKING_URI

DEFAULT_CONFIG = "config/quality_gate.json"


def load_config(path: str) -> dict:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def check(args: argparse.Namespace) -> int:
    config = load_config(args.config)
    threshold = args.min_pr_auc if args.min_pr_auc is not None else float(config["min_pr_auc"])
    metric = args.metric or config.get("metric", "test_pr_auc")
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient()

    run = client.get_run(args.run_id)
    pr_auc = float(run.data.metrics.get(metric, 0.0))
    test_pr_auc = run.data.metrics.get("test_pr_auc")
    versions = client.search_model_versions(f"run_id='{args.run_id}'")
    if not versions:
        print(f"Aucune version enregistree pour le run {args.run_id}", file=sys.stderr)
        return 2
    version = versions[0].version

    test_info = (
        f" (test PR-AUC={float(test_pr_auc):.4f})"
        if metric != "test_pr_auc" and test_pr_auc is not None
        else ""
    )
    if pr_auc < threshold:
        print(
            f"Quality gate REFUSE : {metric}={pr_auc:.4f} < seuil={threshold:.4f} "
            f"(version {version}, @production inchange){test_info}",
            file=sys.stderr,
        )
        return 2

    client.set_registered_model_alias(args.model_name, "production", version)
    print(
        f"Quality gate OK : {metric}={pr_auc:.4f} >= seuil={threshold:.4f} "
        f"-> {args.model_name}@{version} promu @production{test_info}"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--tracking-uri", default=os.getenv("MLFLOW_TRACKING_URI", DEFAULT_TRACKING_URI))
    parser.add_argument("--metric", default=None, help="metrique de decision (defaut: test_pr_auc)")
    parser.add_argument("--min-pr-auc", type=float, default=None)
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    sys.exit(check(args))


if __name__ == "__main__":
    main()
