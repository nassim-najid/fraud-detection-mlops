import pandas as pd
import pytest

from generate import DRIFT_COUNTRIES, generate_transactions, iter_transactions


def test_reproducibilite_graine_fixe():
    a = generate_transactions(500, seed=42)
    b = generate_transactions(500, seed=42)
    pd.testing.assert_frame_equal(a, b)


def test_graine_differente_produit_un_jeu_different():
    a = generate_transactions(200, seed=42)
    b = generate_transactions(200, seed=7)
    assert not a.equals(b)


def test_desequilibre_de_classes():
    df = generate_transactions(10_000, seed=42)
    rate = df["is_fraud"].mean()
    assert 0.01 <= rate <= 0.035


def test_mode_derive_nouveaux_pays_et_montants_plus_eleves():
    base = generate_transactions(10_000, seed=42, drift=False)
    drift = generate_transactions(10_000, seed=42, drift=True)

    assert set(base["pays"]).isdisjoint(DRIFT_COUNTRIES)
    assert set(DRIFT_COUNTRIES).issubset(set(drift["pays"]))
    assert drift["amount_mad"].mean() > base["amount_mad"].mean() * 1.5


def test_flux_bascule_en_derive_a_partir_du_seuil():
    records = list(iter_transactions(120, seed=42, drift_after=60))
    assert len(records) == 120
    assert all(r["pays"] not in DRIFT_COUNTRIES for r in records[:60])
    assert any(r["pays"] in DRIFT_COUNTRIES for r in records[60:])
    ids = [r["transaction_id"] for r in records]
    assert len(set(ids)) == len(ids)


def test_n_negatif_leve_une_erreur():
    with pytest.raises(ValueError):
        generate_transactions(-1)


def test_flux_utilise_une_horodatage_actuelle():
    records = list(iter_transactions(20, seed=42))
    timestamps = pd.to_datetime([r["timestamp"] for r in records], utc=True)
    now = pd.Timestamp.now(tz="UTC")
    assert (now - timestamps).total_seconds().max() < 300
