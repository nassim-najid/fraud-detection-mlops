import pytest

from generate import generate_transactions
from train import split_temporal


def test_split_temporal_ordre_et_tailles():
    df = generate_transactions(1000, seed=42)
    train_df, val_df, test_df = split_temporal(df, 0.6, 0.2, 0.2)

    assert len(train_df) == 600
    assert len(val_df) == 200
    assert len(test_df) == 200
    assert train_df["timestamp"].max() <= val_df["timestamp"].min()
    assert val_df["timestamp"].max() <= test_df["timestamp"].min()


@pytest.mark.parametrize("fractions", [(0.8, 0.2, 0.2), (0.6, 0.2, -0.2)])
def test_split_temporal_rejette_fractions_invalides(fractions):
    df = generate_transactions(100, seed=42)
    with pytest.raises(ValueError):
        split_temporal(df, *fractions)
