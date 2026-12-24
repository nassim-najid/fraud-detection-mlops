"""Lecture des fichiers de configuration partagés par l'entraînement et le flux."""
from __future__ import annotations

import json

DEFAULT_ALERT_THRESHOLD = "config/alert_threshold.json"
DEFAULT_BEST_PARAMS = "config/best_params.json"


def load_json(path: str) -> dict:
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def load_alert_threshold(path: str = DEFAULT_ALERT_THRESHOLD) -> float:
    try:
        return float(load_json(path)["threshold"])
    except FileNotFoundError:
        return 0.5
