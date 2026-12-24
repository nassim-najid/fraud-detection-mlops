#!/usr/bin/env python3
"""Entraînement d'un classifieur de fraude et suivi des expériences dans MLflow."""
from __future__ import annotations

import argparse
import json
import os
import tempfile

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from features import build_features
from schema import validate_transactions

DEFAULT_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5050")
DEFAULT_MODEL_NAME = "fraud-detector"
DEFAULT_EXPERIMENT = "fraud-detection"


def make_model(kind: str, seed: int):
    if kind == "rf":
        return RandomForestClassifier(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=2,
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            max_iter=150,
            max_depth=5,
            learning_rate=0.08,
            random_state=seed,
        )
    raise ValueError(f"modele inconnu: {kind}")


def train(args: argparse.Namespace) -> dict:
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    df = pd.read_csv(args.data)
    validate_transactions(df)
    df = df.sort_values("timestamp").reset_index(drop=True)

    split = int(len(df) * args.train_frac)
    train_df, test_df = df.iloc[:split], df.iloc[split:]
    X_train = build_features(train_df)
    X_test = build_features(test_df)
    y_train = train_df["is_fraud"].to_numpy(dtype=int)
    y_test = test_df["is_fraud"].to_numpy(dtype=int)

    model = make_model(args.model, args.seed)

    with mlflow.start_run(run_name=args.run_name) as run:
        mlflow.log_params({
            "model": args.model,
            "seed": args.seed,
            "train_frac": args.train_frac,
            "n_features": X_train.shape[1],
            "decision_threshold": args.decision_threshold,
            **model.get_params(),
        })

        model.fit(X_train, y_train)
        proba = model.predict_proba(X_test)[:, 1]
        predictions = (proba >= args.decision_threshold).astype(int)

        pr_auc = average_precision_score(y_test, proba)
        roc_auc = roc_auc_score(y_test, proba)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test, predictions, average="binary", zero_division=0
        )

        mlflow.log_metrics({
            "pr_auc": float(pr_auc),
            "roc_auc": float(roc_auc),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "baseline_pr_auc": float(y_test.mean()),
            "n_train": len(y_train),
            "n_test": len(y_test),
        })

        prec_curve, rec_curve, _ = precision_recall_curve(y_test, proba)
        with tempfile.TemporaryDirectory() as tmp:
            curve_path = os.path.join(tmp, "precision_recall.csv")
            pd.DataFrame({"recall": rec_curve, "precision": prec_curve}).to_csv(
                curve_path, index=False
            )
            mlflow.log_artifact(curve_path, artifact_path="evaluation")

        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            input_example=X_train.head(3),
        )
        version = mlflow.register_model(
            f"runs:/{run.info.run_id}/model", args.model_name
        )

        result = {
            "run_id": run.info.run_id,
            "model_name": args.model_name,
            "version": version.version,
            "pr_auc": float(pr_auc),
            "roc_auc": float(roc_auc),
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "baseline_pr_auc": float(y_test.mean()),
        }
        print(json.dumps(result, indent=2))
        return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/transactions.csv")
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model", choices=["rf", "hgb"], default="hgb")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.8)
    parser.add_argument("--decision-threshold", type=float, default=0.5)
    parser.add_argument("--run-name", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
