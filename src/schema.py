"""Validation du contrat de donnees des transactions."""
from __future__ import annotations

import pandas as pd
import pandera as pa

from generate import COUNTRIES, DRIFT_COUNTRIES, MERCHANTS

ALLOWED_COUNTRIES = COUNTRIES + DRIFT_COUNTRIES

TransactionSchema = pa.DataFrameSchema(
    {
        "transaction_id": pa.Column(dtype=str, nullable=False, unique=True),
        "timestamp": pa.Column(
            dtype=str,
            nullable=False,
            checks=pa.Check.str_matches(
                r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d{3})?Z$",
                error="horodatage ISO-8601 UTC attendu",
            ),
        ),
        "amount_mad": pa.Column(
            dtype=float,
            nullable=False,
            checks=[
                pa.Check.gt(0, error="le montant doit etre strictement positif"),
                pa.Check.le(50000, error="montant hors plage"),
            ],
        ),
        "marchand": pa.Column(
            dtype=str,
            nullable=False,
            checks=pa.Check.isin(MERCHANTS),
        ),
        "pays": pa.Column(
            dtype=str,
            nullable=False,
            checks=pa.Check.str_length(2, 2),
        ),
        "heure": pa.Column(dtype="int64", nullable=False, checks=pa.Check.in_range(0, 23)),
        "is_fraud": pa.Column(dtype="int64", nullable=False, checks=pa.Check.isin([0, 1])),
    },
    strict=True,
)


def validate_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Valide un DataFrame de transactions et le renvoie si conforme."""
    return TransactionSchema.validate(df, lazy=True)
