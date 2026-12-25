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
COUNTRIES = ["FR", "DE", "BE", "CH", "ES", "IT", "GB", "US", "NL", "MA"]
COUNTRY_WEIGHTS = [0.62, 0.06, 0.05, 0.04, 0.05, 0.04, 0.05, 0.04, 0.03, 0.02]
DRIFT_COUNTRIES = ["BR", "TR", "CA"]
MERCHANTS = [
    "alimentation", "carburant", "electronique", "voyage",
    "luxe", "sante", "transport", "divertissement",
]
MERCHANT_WEIGHTS = [0.28, 0.14, 0.12, 0.08, 0.06, 0.10, 0.12, 0.10]
FRAUD_MERCHANTS = ["electronique", "voyage", "luxe"]
BASE_FRAUD_RATE = 0.02
START_TS = datetime(2026, 1, 1, tzinfo=timezone.utc)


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

    offsets = np.cumsum(rng.integers(1, 12, size=n))
    timestamps = pd.to_datetime(start) + pd.to_timedelta(offsets, unit="s")

    is_fraud = (rng.random(n) < BASE_FRAUD_RATE).astype("int64")

    countries = COUNTRIES + (DRIFT_COUNTRIES if drift else [])
    weights = COUNTRY_WEIGHTS + ([0.06, 0.04, 0.02] if drift else [])
    weights = np.array(weights, dtype=float)
    weights /= weights.sum()
    pays = rng.choice(countries, size=n, p=weights).astype(object)

    marchands = rng.choice(MERCHANTS, size=n, p=MERCHANT_WEIGHTS).astype(object)

    # Montant log-normal : mediane ~ 25 EUR, queue droite moderee
    amount = np.exp(rng.normal(3.2, 0.85, size=n))
    if drift:
        drift_mask = rng.random(n) < 0.45
        amount[drift_mask] *= rng.uniform(4.0, 10.0, size=drift_mask.sum())

    # Signature fraude : montants eleves, marchands sensibles, pays rares, nuit
    fraud_idx = np.flatnonzero(is_fraud)
    if fraud_idx.size:
        amount[fraud_idx] *= rng.uniform(4.0, 12.0, size=fraud_idx.size)
        marchands[fraud_idx] = rng.choice(FRAUD_MERCHANTS, size=fraud_idx.size)
        rare_pool = DRIFT_COUNTRIES if drift else ["US", "GB", "NL", "MA"]
        pays[fraud_idx] = rng.choice(rare_pool, size=fraud_idx.size)

    amount = np.round(np.clip(amount, 1.0, 50000.0), 2)
    heures = timestamps.hour.to_numpy(dtype="int64")

    return pd.DataFrame({
        "transaction_id": [f"tx_{seed}_{id_offset + i:08d}" for i in range(n)],
        "timestamp": timestamps.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "amount": amount,
        "marchand": marchands,
        "pays": pays,
        "heure": heures,
        "is_fraud": is_fraud,
    })


def iter_transactions(
    n: int,
    seed: int = DEFAULT_SEED,
    drift_after: int | None = None,
    start_ts: datetime | None = None,
) -> Iterator[dict]:
    """Flux de transactions, avec bascule optionnelle en mode derive."""
    normal = generate_transactions(n, seed=seed, drift=False, start_ts=start_ts)
    if drift_after is None or drift_after >= n:
        yield from normal.to_dict(orient="records")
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
    yield from normal.iloc[:drift_after].to_dict(orient="records")
    yield from drifted.to_dict(orient="records")


def cmd_batch(args: argparse.Namespace) -> None:
    df = generate_transactions(args.count, seed=args.seed, drift=args.drift)
    df.to_csv(args.output, index=False)
    print(
        f"{len(df)} transactions ecrites dans {args.output} "
        f"(seed={args.seed}, drift={args.drift}, "
        f"fraude={df['is_fraud'].mean():.2%})"
    )


def cmd_stream(args: argparse.Namespace) -> None:
    producer = None
    if args.sink == "kafka":
        from kafka import KafkaProducer

        producer = KafkaProducer(
            bootstrap_servers=args.bootstrap,
            value_serializer=lambda v: json.dumps(v).encode("utf-8"),
            key_serializer=lambda k: k.encode("utf-8"),
            acks="all",
        )

    count = args.max_events or 1_000_000
    period = 1.0 / args.rate if args.rate > 0 else 0.0
    sent = 0
    try:
        for record in iter_transactions(
            count,
            seed=args.seed,
            drift_after=args.drift_after,
        ):
            if args.drift_after is not None and sent == args.drift_after:
                print(f">>> Derive injectee a partir de l'evenement {sent}", file=sys.stderr)
            # En flux, l'horodatage correspond a l'emission reelle (UTC)
            # afin de mesurer une latence de bout en bout pertinente.
            now = datetime.now(timezone.utc)
            record["timestamp"] = now.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
            record["heure"] = now.hour
            if producer is not None:
                producer.send(args.topic, key=record["transaction_id"], value=record)
            else:
                print(json.dumps(record), flush=True)
            sent += 1
            if period:
                time.sleep(period)
        if producer is not None:
            producer.flush()
    finally:
        if producer is not None:
            producer.close()
    print(f"{sent} transactions publiees (sink={args.sink})", file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    batch = sub.add_parser("batch", help="genere un fichier CSV")
    batch.add_argument("--seed", type=int, default=DEFAULT_SEED)
    batch.add_argument("--output", default="data/transactions.csv")
    batch.add_argument("--count", type=int, default=20_000)
    batch.add_argument("--drift", action="store_true")
    batch.set_defaults(func=cmd_batch)

    stream = sub.add_parser("stream", help="publie un flux de transactions")
    stream.add_argument("--seed", type=int, default=DEFAULT_SEED)
    stream.add_argument("--sink", choices=["kafka", "stdout"], default="kafka")
    stream.add_argument("--bootstrap", default="localhost:9092")
    stream.add_argument("--topic", default="transactions")
    stream.add_argument("--rate", type=float, default=5.0, help="evenements/seconde")
    stream.add_argument("--max-events", type=int, default=None)
    stream.add_argument("--drift-after", type=int, default=None, help="injecte la derive apres N evenements")
    stream.set_defaults(func=cmd_stream)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
