import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from generate import generate_transactions
from schema import validate_transactions


@pytest.mark.parametrize("drift", [False, True])
def test_schema_valide_les_transactions_generees(drift):
    df = generate_transactions(1_000, seed=42, drift=drift)
    validated = validate_transactions(df)
    assert len(validated) == len(df)


def test_schema_rejette_un_montant_negatif():
    df = generate_transactions(20, seed=42)
    df.loc[0, "amount_mad"] = -5.0
    with pytest.raises(SchemaErrors):
        validate_transactions(df)


def test_schema_rejette_une_heure_invalide():
    df = generate_transactions(20, seed=42)
    df.loc[0, "heure"] = 24
    with pytest.raises(SchemaErrors):
        validate_transactions(df)


def test_schema_rejette_une_colonne_inconnue():
    df = generate_transactions(20, seed=42)
    df["colonne_inattendue"] = 1
    with pytest.raises(SchemaErrors):
        validate_transactions(df)
