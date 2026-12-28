#!/usr/bin/env python3
"""Générateur reproductible de transactions bancaires synthétiques.

Deux modes :
  batch  : écrit un jeu de données CSV (versionnable avec DVC)
  stream : publie les transactions dans Kafka (ou sur la sortie standard)
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from typing import Iterator

import numpy as np
import pandas as pd

DEFAULT_SEED = 42
COUNTRIES = ["MA", "FR", "ES", "DE", "IT", "US", "GB", "NL", "BE", "CH"]
COUNTRY_WEIGHTS = [0.88, 0.03, 0.02, 0.015, 0.015, 0.015, 0.01, 0.01, 0.01, 0.005]
DRIFT_COUNTRIES = ["BR", "TR", "CA"]
MERCHANTS = [
    "alimentation", "carburant", "restaurant_cafe", "telecom_factures",
    "retrait_dab", "ecommerce", "electronique", "voyage", "sante", "transport",
]
MERCHANT_WEIGHTS = [0.24, 0.12, 0.14, 0.08, 0.10, 0.08, 0.05, 0.04, 0.07, 0.08]
# Plages de montants en MAD (min, mode, max) par categorie
AMOUNT_RANGES_MAD = {
    "alimentation": (30, 180, 800),
    "carburant": (150, 450, 1200),
    "restaurant_cafe": (20, 120, 600),
    "telecom_factures": (50, 200, 1000),
    "retrait_dab": (200, 1000, 4000),
    "ecommerce": (100, 600, 5000),
    "electronique": (800, 3500, 20000),
    "voyage": (1000, 5000, 30000),
    "sante": (50, 300, 1500),
    "transport": (10, 40, 500),
}
CATEGORY_TYPICAL_MAD = {
    marchand: bounds[1] for marchand, bounds in AMOUNT_RANGES_MAD.items()
}
FRAUD_MERCHANTS = ["electronique", "voyage", "ecommerce", "retrait_dab"]
BASE_FRAUD_RATE = 0.02
START_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)
# Le jeu de référence (20 000 lignes, graine 42) couvre 33 h 07 min 28 s.
# Le mode dérive garde la même fenêtre pour ne pas créer une dérive horaire
# artificielle quand le lot courant contient moins de lignes.
REFERENCE_SPAN_SECONDS = 119_248


def _sample_amounts(rng: np.random.Generator, marchands: np.ndarray) -> np.ndarray:
    amounts = np.empty(len(marchands), dtype=float)
    for marchand, (low, mode, high) in AMOUNT_RANGES_MAD.items():
        mask = marchands == marchand
        n = int(mask.sum())
        if n:
            amounts[mask] = rng.triangular(low, mode, high, size=n)
    return np.round(np.clip(amounts, 10.0, 50000.0), 2)


def generate_transactions(
    n: int,
    seed: int = DEFAULT_SEED,
    drift: bool = False,
    start_ts: datetime | None = None,
    id_offset: int = 0,
) -> pd.DataFrame:
    """Génère `n` transactions déterministes pour une graine donnée.

    En mode `drift`, de nouveaux pays apparaissent et une partie des montants
    est fortement augmentée.
    """
    if n < 0:
        raise ValueError("n doit etre positif")

    rng = np.random.default_rng(seed)
    start = start_ts or START_TS

    if drift:
        offsets = np.sort(rng.integers(0, REFERENCE_SPAN_SECONDS + 1, size=n))
    else:
        offsets = np.cumsum(rng.integers(1, 12, size=n))
    timestamps = pd.to_datetime(start) + pd.to_timedelta(offsets, unit="s")

    heures = timestamps.hour.to_numpy(dtype="int64")
    nuit = (heures < 6) | (heures > 22)
    # La fraude est plus frequente la nuit, tout en conservant un taux moyen de 2 %
    fraud_risk = np.where(nuit, 2.4, 0.7) * BASE_FRAUD_RATE
    fraud_risk *= BASE_FRAUD_RATE / fraud_risk.mean()
    is_fraud = (rng.random(n) < fraud_risk).astype("int64")

    countries = COUNTRIES + (DRIFT_COUNTRIES if drift else [])
    weights = COUNTRY_WEIGHTS + ([0.06, 0.04, 0.02] if drift else [])
    weights = np.array(weights, dtype=float)
    weights /= weights.sum()
    pays = rng.choice(countries, size=n, p=weights).astype(object)

    marchands = rng.choice(MERCHANTS, size=n, p=MERCHANT_WEIGHTS).astype(object)
    amount = _sample_amounts(rng, marchands)

    if drift:
        drift_mask = rng.random(n) < 0.45
        amount[drift_mask] *= rng.uniform(3.0, 8.0, size=drift_mask.sum())

    # Signature fraude : montants eleves, marchands sensibles, pays rares, nuit
    fraud_idx = np.flatnonzero(is_fraud)
    if fraud_idx.size:
        # Anomalie MAD forte mais coherent: ces montants doivent rester nettement
        # superieurs aux plages normales de leurs categories sensibles.
        amount[fraud_idx] *= rng.uniform(6.0, 14.0, size=fraud_idx.size)
        marchands[fraud_idx] = rng.choice(FRAUD_MERCHANTS, size=fraud_idx.size)

        rare_pool = DRIFT_COUNTRIES if drift else ["US", "GB", "FR", "ES", "DE", "IT"]
        pays[fraud_idx] = rng.choice(rare_pool, size=fraud_idx.size)

        # Garder une minorite de fraudes au Maroc evite une dependance artificielle
        # a l'indicateur pays et reste realiste pour les transactions domestiques.
        domestic = rng.random(fraud_idx.size) < 0.20
        pays[fraud_idx[domestic]] = "MA"

        # Montants très élevés après remplacement de la catégorie frauduleuse.
        for marchand in FRAUD_MERCHANTS:
            positions = fraud_idx[marchands[fraud_idx] == marchand]
            if positions.size:
                typical = CATEGORY_TYPICAL_MAD[ marchand ]
                amount[positions] = np.maximum(
                    amount[positions],
                    typical * rng.uniform(8.0, 15.0, size=positions.size),
                )

    amount = np.round(np.clip(amount, 10.0, 50000.0), 2)

    return pd.DataFrame({
        "transaction_id": [f"tx_{seed}_{id_offset + i:08d}" for i in range(n)],
        "timestamp": timestamps.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "amount_mad": amount,
        "marchand": marchands,
        "pays": pays,
        "heure": heures,
        "is_fraud": is_fraud,
    })


def _emit_timestamp(clock=None) -> tuple[str, int]:
    """Horodatage UTC et heure de l'instant d'émission de l'événement."""
    now = clock() if clock is not None else datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    else:
        now = now.astimezone(timezone.utc)
    stamp = now.strftime("%Y-%m-%dT%H:%M:%S.") + f"{now.microsecond // 1000:03d}Z"
    return stamp, int(now.hour)


def iter_transactions(
    n: int,
    seed: int = DEFAULT_SEED,
    drift_after: int | None = None,
    start_ts: datetime | None = None,
    clock=None,
) -> Iterator[dict]:
    """Flux de transactions, avec bascule optionnelle en mode derive.

    Chaque événement reçoit son timestamp UTC au moment de son émission, pas
    à partir d'un horaire futur calculé à l'avance. Le mode batch garde le jeu
    historique reproductible daté du 1er janvier 2026.
    """
    live_start = start_ts or datetime.now(timezone.utc).replace(microsecond=0)
    normal = generate_transactions(n, seed=seed, drift=False, start_ts=live_start)

    if drift_after is None or drift_after >= n:
        for record in normal.to_dict(orient="records"):
            stamp, heure = _emit_timestamp(clock)
            record["timestamp"] = stamp
            record["heure"] = heure
            yield record
        return

    drift_start = datetime.fromisoformat(
        normal.loc[drift_after, "timestamp"].replace("Z", "+00:00")
    )
    drifted = generate_transactions(
        n - drift_after,
        seed=seed + 100_000,
        drift=True,
        start_ts=drift_start,
        id_offset=drift_after,
    )
    records = normal.iloc[:drift_after].to_dict(orient="records") + drifted.to_dict(orient="records")
    for record in records:
        stamp, heure = _emit_timestamp(clock)
        record["timestamp"] = stamp
        record["heure"] = heure
        yield record


def cmd_batch(args: argparse.Namespace) -> None:
    df = generate_transactions(args.count, seed=args.seed, drift=args.drift)
    df.to_csv(args.output, index=False)
    fraud_rate = df["is_fraud"].mean() * 100
    print(
        f"{len(df)} transactions ecrites dans {args.output} "
        f"(seed={args.seed}, drift={args.drift}, fraude={fraud_rate:.2f}%)"
    )


def build_kafka_producer(bootstrap_servers: str):
    try:
        from kafka import KafkaProducer
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "kafka-python n'est pas installe. Lancez `pip install -r requirements.txt`."
        ) from exc
    return KafkaProducer(
        bootstrap_servers=bootstrap_servers,
        value_serializer=lambda payload: json.dumps(payload).encode("utf-8"),
        key_serializer=lambda key: key.encode("utf-8"),
    )


def cmd_stream(args: argparse.Namespace) -> None:
    producer = None
    if args.sink == "kafka":
        producer = build_kafka_producer(args.bootstrap)

    events = iter_transactions(
        args.max_events,
        seed=args.seed,
        drift_after=args.drift_after,
    )
    for i, event in enumerate(events, start=1):
        if producer is None:
            sys.stdout.write(json.dumps(event) + "\n")
            sys.stdout.flush()
        else:
            producer.send(args.topic, key=event["transaction_id"], value=event)
            if i % 100 == 0:
                producer.flush()
            print(f"sent {event['transaction_id']} pays={event['pays']} amount_mad={event['amount_mad']}")

        if args.rate > 0 and i < args.max_events:
            time.sleep(1.0 / args.rate)

    if producer is not None:
        producer.flush()
        producer.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    batch = sub.add_parser("batch", help="genere un CSV")
    batch.add_argument("--output", default="data/transactions.csv")
    batch.add_argument("--count", type=int, default=20000)
    batch.add_argument("--seed", type=int, default=DEFAULT_SEED)
    batch.add_argument("--drift", action="store_true")
    batch.set_defaults(func=cmd_batch)

    stream = sub.add_parser("stream", help="publie des evenements")
    stream.add_argument("--sink", choices=["kafka", "stdout"], default="kafka")
    stream.add_argument("--bootstrap", default="localhost:9092")
    stream.add_argument("--topic", default="transactions")
    stream.add_argument("--max-events", type=int, default=5000)
    stream.add_argument("--rate", type=float, default=20.0, help="evenements par seconde")
    stream.add_argument("--seed", type=int, default=DEFAULT_SEED)
    stream.add_argument("--drift-after", type=int, default=None)
    stream.set_defaults(func=cmd_stream)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
