#!/usr/bin/env python3
"""Entraînement d'un classifieur de fraude et suivi des expériences dans MLflow.

Découpage temporel 70/15/15 :
- entraînement (70 % les plus anciennes) : ajustement du modèle ;
- validation (15 % suivantes) : réglage des hyperparamètres et du seuil d'alerte ;
- test (15 % les plus récentes) : évaluation unique de reporting (jamais utilisé par le quality gate).
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from config import load_alert_threshold, load_json
from features import build_features
from schema import validate_transactions

DEFAULT_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5050")
DEFAULT_MODEL_NAME = "fraud-detector"
DEFAULT_EXPERIMENT = "fraud-detection"


def make_model(kind: str, seed: int, params: dict | None = None):
    extra = dict(params or {})
    if kind == "rf":
        options = dict(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced_subsample",
            random_state=seed,
            n_jobs=2,
        )
        options.update(extra)
        options["class_weight"] = "balanced_subsample"  # desequilibre traite sur l'entrainement uniquement
        return RandomForestClassifier(**options)
    if kind == "hgb":
        options = dict(
            max_iter=150,
            max_depth=5,
            learning_rate=0.08,
            random_state=seed,
        )
        options.update(extra)
        return HistGradientBoostingClassifier(**options)
    raise ValueError(f"modele inconnu: {kind}")


def split_temporal(
    df: pd.DataFrame, train_frac: float, val_frac: float, test_frac: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Découpe chronologique en entraînement, validation et test."""
    if abs(train_frac + val_frac + test_frac - 1.0) > 1e-6:
        raise ValueError("les fractions train/val/test doivent sommer a 1")
    if min(train_frac, val_frac, test_frac) <= 0:
        raise ValueError("les fractions doivent etre strictement positives")
    ordered = df.sort_values("timestamp").reset_index(drop=True)
    n_train = int(len(ordered) * train_frac)
    n_val = int(len(ordered) * val_frac)
    train_df = ordered.iloc[:n_train]
    val_df = ordered.iloc[n_train : n_train + n_val]
    test_df = ordered.iloc[n_train + n_val :]
    if min(len(train_df), len(val_df), len(test_df)) == 0:
        raise ValueError("jeu trop petit pour trois decoupages")
    return train_df, val_df, test_df


def evaluate(model, features: pd.DataFrame, labels: np.ndarray, threshold: float) -> dict:
    proba = model.predict_proba(features)[:, 1]
    predictions = (proba >= threshold).astype(int)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, predictions, average="binary", zero_division=0
    )
    prec_curve, rec_curve, _ = precision_recall_curve(labels, proba)
    return {
        "pr_auc": float(average_precision_score(labels, proba)),
        "roc_auc": float(roc_auc_score(labels, proba)),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "curve": pd.DataFrame({"recall": rec_curve, "precision": prec_curve}),
    }


def train(args: argparse.Namespace) -> dict:
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment(args.experiment)

    df = pd.read_csv(args.data)
    if args.extra_data:
        extra = pd.read_csv(args.extra_data)
        df = pd.concat([df, extra], ignore_index=True)
    validate_transactions(df)
    params = load_json(args.params).get("params") if args.params else None
    threshold = (
        args.decision_threshold
        if args.decision_threshold is not None
        else load_alert_threshold()
    )
    train_df, val_df, test_df = split_temporal(
        df, args.train_frac, args.val_frac, args.test_frac
    )
    X_train, X_val, X_test = (
        build_features(train_df),
        build_features(val_df),
        build_features(test_df),
    )
    y_train = train_df["is_fraud"].to_numpy(dtype=int)
    y_val = val_df["is_fraud"].to_numpy(dtype=int)
    y_test = test_df["is_fraud"].to_numpy(dtype=int)

    model = make_model(args.model, args.seed, params)

    with mlflow.start_run(run_name=args.run_name) as run:
        mlflow.log_params({
            "model": args.model,
            "seed": args.seed,
            "train_frac": args.train_frac,
            "val_frac": args.val_frac,
            "test_frac": args.test_frac,
            "n_features": X_train.shape[1],
            "decision_threshold": threshold,
            **model.get_params(),
        })

        model.fit(X_train, y_train)
        val_scores = evaluate(model, X_val, y_val, threshold)
        test_scores = evaluate(model, X_test, y_test, threshold)

        mlflow.log_metrics({
            "val_pr_auc": val_scores["pr_auc"],
            "val_roc_auc": val_scores["roc_auc"],
            "val_precision": val_scores["precision"],
            "val_recall": val_scores["recall"],
            "val_f1": val_scores["f1"],
            "test_pr_auc": test_scores["pr_auc"],
            "test_roc_auc": test_scores["roc_auc"],
            "test_precision": test_scores["precision"],
            "test_recall": test_scores["recall"],
            "test_f1": test_scores["f1"],
            "baseline_pr_auc": float(y_test.mean()),
            "n_train": len(y_train),
            "n_val": len(y_val),
            "n_test": len(y_test),
        })

        with tempfile.TemporaryDirectory() as tmp:
            for name, scores in (("val", val_scores), ("test", test_scores)):
                curve_path = os.path.join(tmp, f"{name}_precision_recall.csv")
                scores["curve"].to_csv(curve_path, index=False)
                mlflow.log_artifact(curve_path, artifact_path="evaluation")

        mlflow.sklearn.log_model(
            model,
            artifact_path="model",
            input_example=X_train.head(3),
        )
        version = None
        if args.register:
            version = mlflow.register_model(
                f"runs:/{run.info.run_id}/model", args.model_name
            ).version

        result = {
            "run_id": run.info.run_id,
            "model_name": args.model_name,
            "version": version,
            "val_pr_auc": val_scores["pr_auc"],
            "test_pr_auc": test_scores["pr_auc"],
            "val_precision": val_scores["precision"],
            "val_recall": val_scores["recall"],
            "test_precision": test_scores["precision"],
            "test_recall": test_scores["recall"],
            "baseline_pr_auc": float(y_test.mean()),
        }
        print(json.dumps(result, indent=2))
        return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/transactions.csv")
    parser.add_argument(
        "--extra-data",
        default=None,
        help="CSV supplémentaire validé (ex. lot dérivé) ajouté au jeu d'entraînement",
    )
    parser.add_argument("--tracking-uri", default=DEFAULT_TRACKING_URI)
    parser.add_argument("--experiment", default=DEFAULT_EXPERIMENT)
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--model", choices=["rf", "hgb"], default="rf")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--params", default=None, help="fichier JSON des hyperparametres (Optuna)")
    parser.add_argument("--decision-threshold", type=float, default=None)
    parser.add_argument("--no-register", dest="register", action="store_false", default=True)
    parser.add_argument("--run-name", default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
