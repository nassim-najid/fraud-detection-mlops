#!/usr/bin/env python3
"""Réglage des hyperparamètres (Optuna) et du seuil d'alerte sur la validation.

Le jeu de test n'est jamais touché ici : il reste réservé à l'évaluation unique
du quality gate dans `src/train.py` puis `src/quality_gate.py`.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import optuna
import pandas as pd
from optuna.samplers import TPESampler
from sklearn.metrics import precision_recall_curve

from config import DEFAULT_ALERT_THRESHOLD, DEFAULT_BEST_PARAMS
from features import build_features
from schema import validate_transactions
from train import evaluate, make_model, split_temporal

optuna.logging.set_verbosity(optuna.logging.WARNING)


def suggest_params(trial: optuna.Trial, kind: str) -> dict:
    if kind == "rf":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 6, 16),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 15),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", 0.5, 0.8]),
        }
    if kind == "hgb":
        return {
            "max_iter": trial.suggest_int("max_iter", 100, 300, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.15, log=True),
            "l2_regularization": trial.suggest_float("l2_regularization", 0.0, 1.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 60, step=10),
        }
    raise ValueError(f"modele inconnu: {kind}")


def select_threshold(labels: np.ndarray, proba: np.ndarray) -> dict:
    """Choix du seuil maximisant le F1 sur la validation."""
    precision, recall, thresholds = precision_recall_curve(labels, proba)
    # precision/recall ont une valeur supplementaire sans seuil associe
    precision, recall = precision[:-1], recall[:-1]
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision),
        where=(precision + recall) > 0,
    )
    best = int(np.argmax(f1))
    return {
        "threshold": float(thresholds[best]),
        "val_f1": float(f1[best]),
        "val_precision": float(precision[best]),
        "val_recall": float(recall[best]),
    }


def tune(args: argparse.Namespace) -> dict:
    df = pd.read_csv(args.data)
    validate_transactions(df)
    train_df, val_df, _ = split_temporal(df, args.train_frac, args.val_frac, args.test_frac)
    X_train, X_val = build_features(train_df), build_features(val_df)
    y_train = train_df["is_fraud"].to_numpy(dtype=int)
    y_val = val_df["is_fraud"].to_numpy(dtype=int)

    def objective(trial: optuna.Trial) -> float:
        params = suggest_params(trial, args.model)
        model = make_model(args.model, args.seed, params)
        model.fit(X_train, y_train)
        return evaluate(model, X_val, y_val, 0.5)["pr_auc"]

    study = optuna.create_study(
        direction="maximize", sampler=TPESampler(seed=args.seed)
    )
    study.optimize(objective, n_trials=args.trials)

    best_model = make_model(args.model, args.seed, study.best_params)
    best_model.fit(X_train, y_train)
    proba = best_model.predict_proba(X_val)[:, 1]
    threshold_info = select_threshold(y_val, proba)

    params_doc = {"model": args.model, "params": study.best_params}
    with open(args.params_out, "w", encoding="utf-8") as file:
        json.dump(params_doc, file, indent=2, ensure_ascii=False)
    with open(args.threshold_out, "w", encoding="utf-8") as file:
        json.dump(threshold_info, file, indent=2, ensure_ascii=False)

    result = {
        "model": args.model,
        "val_pr_auc": float(study.best_value),
        "best_params": study.best_params,
        "threshold": threshold_info,
    }
    print(json.dumps(result, indent=2))
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/transactions.csv")
    parser.add_argument("--model", choices=["rf", "hgb"], default="rf")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--trials", type=int, default=15)
    parser.add_argument("--train-frac", type=float, default=0.70)
    parser.add_argument("--val-frac", type=float, default=0.15)
    parser.add_argument("--test-frac", type=float, default=0.15)
    parser.add_argument("--params-out", default=DEFAULT_BEST_PARAMS)
    parser.add_argument("--threshold-out", default=DEFAULT_ALERT_THRESHOLD)
    return parser


def main() -> None:
    tune(build_parser().parse_args())


if __name__ == "__main__":
    main()
