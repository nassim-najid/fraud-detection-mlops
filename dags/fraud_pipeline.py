"""DAG Airflow : contrôle de dérive, réentraînement et quality gate.

Étapes :
1. Générer un lot courant avec dérive (mêmes pays inconnus et montants gonflés).
2. Mesurer la dérive Evidently par rapport au jeu de référence.
3. Si dérive détectée : réentraîner sur le jeu de référence + le lot courant,
   puis appliquer le quality gate sur la PR-AUC de validation.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.exceptions import AirflowSkipException
from airflow.operators.python import PythonOperator, ShortCircuitOperator

PROJECT_DIR = Path(os.getenv("PROJECT_DIR", "/opt/airflow/project"))
SRC = PROJECT_DIR / "src"
DATA = PROJECT_DIR / "data"
# Le volume AIRFLOW_HOME est ecrivable par l'utilisateur airflow du conteneur.
WORK = Path(os.getenv("AIRFLOW_HOME", "/opt/airflow")) / "fraud_runs"
REPORTS = WORK / "reports"
CURRENT = WORK / "drifted_current.csv"
PYTHON = sys.executable


def _run(cmd: list[str], allowed_codes: tuple[int, ...] = (0,)) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(SRC)
    env.setdefault("MLFLOW_TRACKING_URI", "http://mlflow:5000")
    result = subprocess.run(cmd, cwd=PROJECT_DIR, env=env, text=True, capture_output=True)
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    if result.returncode not in allowed_codes:
        raise RuntimeError(f"commande en echec ({result.returncode}): {' '.join(cmd)}")
    return result


def generate_current(**_context):
    REPORTS.mkdir(parents=True, exist_ok=True)
    _run([PYTHON, str(SRC / "generate.py"), "batch", "--output", str(CURRENT), "--count", "5000", "--seed", "99", "--drift"])
    return str(CURRENT)


def detect_drift(**context):
    result = _run([
        PYTHON, str(SRC / "drift.py"),
        "--reference", str(DATA / "transactions.csv"),
        "--current", str(CURRENT),
        "--report", str(REPORTS / "drift.html"),
        "--json", str(REPORTS / "drift.json"),
    ], allowed_codes=(0, 2))
    # drift.py imprime un resume JSON sur stdout
    start = result.stdout.rfind("{")
    summary = json.loads(result.stdout[start:]) if start >= 0 else {}
    drifted = bool(summary.get("drift_detected")) or result.returncode == 2
    context["ti"].xcom_push(key="drift_detected", value=drifted)
    context["ti"].xcom_push(key="drift_summary", value=summary)
    print(f"drift_detected={drifted}")
    return drifted


def should_retrain(**context) -> bool:
    drifted = context["ti"].xcom_pull(key="drift_detected", task_ids="detect_drift")
    if not drifted:
        raise AirflowSkipException("Pas de dérive détectée : réentraînement ignoré.")
    return True


def _extract_json(stdout: str) -> dict:
    start = stdout.rfind("{")
    if start < 0:
        raise ValueError(f"JSON introuvable dans la sortie: {stdout[-500:]}")
    payload, _ = json.JSONDecoder().raw_decode(stdout[start:])
    return payload


def retrain_model(**context):
    # Le réentraînement combine le jeu de référence et le lot dérivé validé.
    # Le découpage temporel 70/15/15 de train.py est appliqué à cet ensemble.
    result = _run([
        PYTHON, str(SRC / "train.py"),
        "--model", "rf",
        "--data", str(DATA / "transactions.csv"),
        "--extra-data", str(CURRENT),
        "--params", str(PROJECT_DIR / "config/best_params.json"),
        "--run-name", f"airflow-{datetime.utcnow().strftime('%Y%m%dT%H%M%SZ')}",
    ])
    payload = _extract_json(result.stdout)
    context["ti"].xcom_push(key="run_id", value=payload["run_id"])
    print(f"run_id={payload['run_id']}")
    return payload["run_id"]


def quality_gate(**context):
    run_id = context["ti"].xcom_pull(key="run_id", task_ids="retrain_model")
    if not run_id:
        raise ValueError("run_id absent : quality gate impossible")
    _run([
        PYTHON, str(SRC / "quality_gate.py"),
        "--run-id", run_id,
        "--config", str(PROJECT_DIR / "config/quality_gate.json"),
    ])


with DAG(
    dag_id="fraud_detection_pipeline",
    description="Contrôle de dérive puis réentraînement et quality gate",
    start_date=datetime(2026, 1, 1),
    schedule="@daily",
    catchup=False,
    default_args={"retries": 0, "retry_delay": timedelta(minutes=2)},
    tags=["fraud", "mlops"],
) as dag:
    t_generate = PythonOperator(task_id="generate_current_batch", python_callable=generate_current)
    t_drift = PythonOperator(task_id="detect_drift", python_callable=detect_drift)
    t_gate = ShortCircuitOperator(task_id="drift_gate", python_callable=should_retrain)
    t_train = PythonOperator(task_id="retrain_model", python_callable=retrain_model)
    t_quality = PythonOperator(task_id="quality_gate", python_callable=quality_gate)

    t_generate >> t_drift >> t_gate >> t_train >> t_quality
