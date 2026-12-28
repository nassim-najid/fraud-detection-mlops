"""Construction des lignes de prédiction et écriture dans MySQL."""
from __future__ import annotations

import pandas as pd
import pymysql

INSERT_PREDICTION = """
INSERT INTO predictions
    (transaction_id, timestamp_utc, amount_mad, marchand, pays, heure,
     is_fraud, fraud_probability, alert, model_version)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
ON DUPLICATE KEY UPDATE
    fraud_probability = VALUES(fraud_probability),
    alert = VALUES(alert),
    model_version = VALUES(model_version)
"""

INSERT_METRICS = """
INSERT INTO metrics
    (n_events, n_alerts, avg_latency_ms, max_latency_ms, model_version)
VALUES (%s, %s, %s, %s, %s)
"""


def build_prediction_rows(
    pdf: pd.DataFrame,
    probabilities,
    model_version: str,
    alert_threshold: float = 0.5,
    now: pd.Timestamp | None = None,
) -> tuple[list[tuple], tuple]:
    """Prépare les lignes `predictions` et la ligne de `metrics` d'un lot."""
    now_ts = now if now is not None else pd.Timestamp.now(tz="UTC")
    if now_ts.tzinfo is None:
        now_ts = now_ts.tz_localize("UTC")
    else:
        now_ts = now_ts.tz_convert("UTC")

    event_ts = pd.to_datetime(pdf["timestamp"], utc=True, format="ISO8601")
    event_ts = pd.to_datetime(event_ts, utc=True)

    # Aucun plancher : une latence négative signale un horodatage en avance
    # et doit rester visible dans les métriques.
    latency_ms = (now_ts - event_ts).dt.total_seconds() * 1000.0
    sql_timestamps = event_ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    alerts = (probabilities >= alert_threshold).astype(int)

    rows = [
        (
            str(row.transaction_id),
            ts_sql,
            float(row.amount_mad),
            str(row.marchand),
            str(row.pays),
            int(row.heure),
            int(row.is_fraud),
            float(probability),
            int(alert),
            str(model_version),
        )
        for (_, row), probability, alert, ts_sql in zip(
            pdf.iterrows(), probabilities, alerts, sql_timestamps
        )
    ]
    metrics_row = (
        len(rows),
        int(alerts.sum()),
        float(latency_ms.mean()),
        float(latency_ms.max()),
        str(model_version),
    )
    return rows, metrics_row


def write_batch(
    rows: list[tuple],
    metrics_row: tuple,
    *,
    host: str,
    port: int,
    user: str,
    password: str,
    database: str,
) -> None:
    """Écrit un lot de prédictions et sa ligne de métriques dans MySQL."""
    connection = pymysql.connect(
        host=host,
        port=port,
        user=user,
        password=password,
        database=database,
        autocommit=True,
    )
    try:
        with connection.cursor() as cursor:
            if rows:
                cursor.executemany(INSERT_PREDICTION, rows)
            cursor.execute(INSERT_METRICS, metrics_row)
    finally:
        connection.close()
