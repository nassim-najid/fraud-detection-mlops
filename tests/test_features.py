import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS, build_features
from generate import generate_transactions


def test_features_colonnes_fixes_et_sans_nan():
    df = generate_transactions(500, seed=42)
    X = build_features(df)
    assert list(X.columns) == FEATURE_COLUMNS
    assert not X.isna().any().any()
    assert (X["amount_log"] >= 0).all()


def test_pays_inconnu_est_traite_sans_erreur():
    df = generate_transactions(20, seed=42, drift=True)
    X = build_features(df)
    inconnus = ~df["pays"].isin(["FR", "DE", "BE", "CH", "ES", "IT", "GB", "US", "NL", "LU"])
    assert inconnus.any()
    assert (X.loc[inconnus, "pays_connu"] == 0).all()
