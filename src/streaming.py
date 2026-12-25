#!/usr/bin/env python3
"""Job Spark Structured Streaming : Kafka -> modèle @production -> MySQL.

Le modèle est chargé une fois au démarrage depuis l'alias @production de MLflow.
Toute promotion d'une nouvelle version impose un redémarrage du job pour la reprendre.
"""
from __future__ import annotations

import argparse
import os
import sys

import mlflow
from mlflow.tracking import MlflowClient
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, from_json
from pyspark.sql.types import (
    DoubleType,
    IntegerType,
    StringType,
    StructField,
    StructType,
)

from config import load_alert_threshold
from db import build_prediction_rows, write_batch
from features import build_features

EVENT_SCHEMA = StructType([
    StructField("transaction_id", StringType(), True),
    StructField("timestamp", StringType(), True),
    StructField("amount_mad", DoubleType(), True),
    StructField("marchand", StringType(), True),
    StructField("pays", StringType(), True),
    StructField("heure", IntegerType(), True),
    StructField("is_fraud", IntegerType(), True),
])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bootstrap", default="kafka:29092")
    parser.add_argument("--topic", default="transactions")
    parser.add_argument("--trigger", default="1 second")
    parser.add_argument("--checkpoint", default="/app/checkpoints/fraud-streaming")
    parser.add_argument("--master", default="local[2]")
    parser.add_argument("--driver-memory", default=os.getenv("SPARK_DRIVER_MEMORY", "1200m"))
    parser.add_argument("--mlflow-uri", default=os.getenv("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
    parser.add_argument("--model-name", default="fraud-detector")
    parser.add_argument("--alert-threshold", type=float, default=None)
    parser.add_argument("--mysql-host", default="mysql")
    parser.add_argument("--mysql-port", type=int, default=3306)
    parser.add_argument("--mysql-user", default="fraud")
    parser.add_argument("--mysql-password", default="local_fraud_password")
    parser.add_argument("--mysql-database", default="fraud")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    alert_threshold = (
        args.alert_threshold
        if args.alert_threshold is not None
        else load_alert_threshold()
    )

    mlflow.set_tracking_uri(args.mlflow_uri)
    client = MlflowClient()
    version = client.get_model_version_by_alias(args.model_name, "production").version
    model = mlflow.pyfunc.load_model(f"models:/{args.model_name}@production")
    print(f"Modele charge : {args.model_name}@production (v{version})", flush=True)

    spark = (
        SparkSession.builder
        .appName("fraud-streaming")
        .master(args.master)
        .config("spark.driver.memory", args.driver_memory)
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")

    def score_batch(batch_df, batch_id: int) -> None:
        pdf = batch_df.toPandas()
        if pdf.empty:
            return
        probabilities = model.predict(build_features(pdf))
        rows, metrics_row = build_prediction_rows(
            pdf, probabilities, version, alert_threshold
        )
        write_batch(
            rows,
            metrics_row,
            host=args.mysql_host,
            port=args.mysql_port,
            user=args.mysql_user,
            password=args.mysql_password,
            database=args.mysql_database,
        )
        print(f"Lot {batch_id}: {len(rows)} transactions, {metrics_row[1]} alertes", flush=True)

    raw = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", args.bootstrap)
        .option("subscribe", args.topic)
        .option("startingOffsets", "latest")
        .load()
    )
    events = (
        raw.select(from_json(col("value").cast("string"), EVENT_SCHEMA).alias("e"))
        .select("e.*")
        .filter(col("transaction_id").isNotNull())
    )

    query = (
        events.writeStream
        .foreachBatch(score_batch)
        .trigger(processingTime=args.trigger)
        .option("checkpointLocation", args.checkpoint)
        .start()
    )
    query.awaitTermination()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # pragma: no cover
        print(f"Arret du job de streaming : {exc}", file=sys.stderr)
        raise
