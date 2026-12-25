"""Construction des features partagées entre l'entraînement et le scoring en flux."""
from __future__ import annotations

import numpy as np
import pandas as pd

from generate import CATEGORY_TYPICAL_MAD, COUNTRIES, MERCHANTS

FEATURE_COLUMNS = [
    "amount_log",
    "amount_ratio_log",
    "heure",
    "nuit",
    "weekend",
    "pays_connu",
    *[f"pays_{pays}" for pays in COUNTRIES],
    *[f"marchand_{marchand}" for marchand in MERCHANTS],
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Transforme un lot de transactions en matrice numérique à colonnes fixes.

    Les pays inconnus (dérive) sont représentés par `pays_connu = 0` et des
    indicateurs pays à zéro, ce qui permet au modèle de continuer à scorer.
    """
    amount = df["amount_mad"].to_numpy(dtype=float)
    heure = df["heure"].to_numpy(dtype=int)
    timestamps = pd.to_datetime(df["timestamp"], utc=True, format="ISO8601")

    features = pd.DataFrame(index=df.index)
    typical = df["marchand"].map(CATEGORY_TYPICAL_MAD).to_numpy(dtype=float)
    typical = np.where(np.isfinite(typical) & (typical > 0), typical, 1.0)
    features["amount_log"] = np.log1p(amount)
    features["amount_ratio_log"] = np.log1p(amount / typical)
    features["heure"] = heure.astype(float)
    features["nuit"] = ((heure < 6) | (heure > 22)).astype(float)
    features["weekend"] = (timestamps.dt.dayofweek >= 5).astype(float)
    features["pays_connu"] = df["pays"].isin(COUNTRIES).astype(float)

    for pays in COUNTRIES:
        features[f"pays_{pays}"] = (df["pays"] == pays).astype(float)
    for marchand in MERCHANTS:
        features[f"marchand_{marchand}"] = (df["marchand"] == marchand).astype(float)

    return features[FEATURE_COLUMNS]
