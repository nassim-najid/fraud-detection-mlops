# Real-Time Bank Fraud Detection

Plateforme de détection de fraude bancaire en temps réel : génération reproductible de transactions, ingestion en continu, scoring par un modèle de classification promu en production, persistance des alertes et supervision.

**Objectif opérationnel :** identifier une transaction suspecte et produire une alerte en moins de 2 secondes.

## Architecture

Voir [`docs/architecture.md`](docs/architecture.md) pour le schéma d'ensemble, le contrat de données, la configuration des services et le scénario de dérive.

## Ce que fait la plateforme

Les transactions arrivent en continu, sont enrichies et scorées en moins de 2 secondes, puis les alertes sont stockées et visualisées. Le modèle est suivi, contrôlé et réentraîné lorsque les données changent.

### Circulation et stockage des données

- **Kafka (KRaft)** : topic `transactions`
- **Spark Structured Streaming** : fenêtrage / trigger 1 s, enrichment des features, scoring, écriture MySQL
- **MySQL** : tables `predictions` (dont la colonne `alert`) et `metrics`
- **Airflow** : DAG de vérification de dérive et de réentraînement
- **DVC** : versionnement des jeux de données sur remote local

### Modèle, validation et suivi

- **Pandera** : validation du schéma des transactions
- **scikit-learn** : Random Forest / Gradient Boosting sur classes déséquilibrées
- **Optuna** : réglage des hyperparamètres et du seuil d'alerte sur la validation
- **PR-AUC** : métrique de sélection et quality gate (découpage temporel 70/15/15)
- **MLflow Tracking & Model Registry** : suivi des runs et alias `@production`
- **Evidently** : détection de dérive des données
- **Grafana** : débit, prédictions, alertes et latence de bout en bout

## Stack et contraintes

Tous les composants sont open source et déployés via Docker Compose. Les profils Compose permettent de démarrer uniquement les services nécessaires.

Aucune donnée bancaire réelle n'est utilisée : l'ensemble des transactions est synthétique, généré avec une graine fixe.

## Étapes de mise en place

1. Socle : structure du dépôt, schéma d'architecture, configuration Compose, générateur de données, versionnement DVC et validation Pandera.
2. Modèle : entraînement, suivi MLflow, quality gate et promotion `@production`.
3. Flux temps réel : Kafka, Spark Structured Streaming, écriture MySQL.
4. Supervision : dashboard Grafana et mesure de latence.
5. Orchestration et intégration continue : DAG Airflow, contrôle de dérive Evidently, pipeline CI.
6. Scénario de dérive : injection contrôlée de nouveaux pays et de montants élevés, détection, réentraînement et réévaluation.

## Environnement de développement

Toutes les dépendances Python sont installées dans un environnement virtuel local (`.venv`) :

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
```

## Données et validation

```bash
# Jeu de référence reproductible (graine 42)
.venv/bin/python src/generate.py batch --output data/transactions.csv --count 20000 --seed 42

# Versionnement DVC (remote local hors du dépôt : ../dvc_store)
.venv/bin/dvc add data/transactions.csv
.venv/bin/dvc push

# Traitement du flux en local (sans Kafka) ou vers Kafka
.venv/bin/python src/generate.py stream --sink stdout --max-events 20
.venv/bin/python src/generate.py stream --bootstrap localhost:9092 --rate 5 --drift-after 200
```

Le schéma des transactions est validé par `src/schema.py` (Pandera) et couvert par les tests dans `tests/`.

## Modèle et quality gate

Avec le service MLflow démarré (`docker compose --profile core up -d mlflow`, interface sur `http://localhost:5050`) :

```bash
.venv/bin/python src/tune.py --model rf --trials 15
.venv/bin/python src/train.py --model rf --params config/best_params.json --run-name ma-session
.venv/bin/python src/quality_gate.py --run-id <RUN_ID>
```

Le détail des features, des métriques, du seuil PR-AUC et de la promotion `@production` figure dans [`docs/model.md`](docs/model.md).

## Détection de dérive

La dérive est mesurée avec Evidently en comparant un lot courant au jeu de référence (mêmes features que le modèle). Les données de dérive (pays réels non vus à l'entraînement `BR`, `TR`, `CA`, montants gonflés) sont générées à part.

```bash
.venv/bin/python src/generate.py batch --output data/drifted.csv --count 5000 --seed 99 --drift
.venv/bin/python src/drift.py --reference data/transactions.csv --current data/drifted.csv --report reports/drift.html
```

La commande produit `reports/drift.html` et `reports/drift.json`, puis retourne le code `2` si au moins 10 % des colonnes dérivent (sinon `0`), ce qui permet de déclencher le réentraînement. Le seuil est réglable avec `--drift-share`.

## Flux temps réel

```bash
# Démarrer l'infrastructure (profil core)
docker compose --profile core up -d

# Lancer le job Spark Structured Streaming dans le conteneur Spark
docker exec -d fraud-spark spark-submit \
  --master local[2] \
  --conf spark.jars.ivy=/home/spark/.ivy2 \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.2.0 \
  /app/src/streaming.py --bootstrap kafka:29092 --trigger "1 second"

# Publier des transactions (depuis l'hôte)
.venv/bin/python src/generate.py stream --bootstrap localhost:9092 --rate 5 --max-events 500
.venv/bin/python src/generate.py stream --bootstrap localhost:9092 --rate 5 --drift-after 200
```

Les prédictions et alertes sont écrites dans MySQL (`localhost:3307`, base `fraud`), et les métriques de lot (débit, alertes, latence) dans la table `metrics`.

## Orchestration et intégration continue

Le DAG `fraud_detection_pipeline` (`dags/fraud_pipeline.py`) génère un lot courant, mesure la dérive avec Evidently, puis réentraîne le modèle et applique le quality gate uniquement si la dérive est détectée.

```bash
docker compose --profile core --profile orchestration up -d --build
# Interface Airflow : http://localhost:8081
```

La CI GitHub Actions (`.github/workflows/ci.yml`) exécute les tests, la validation Pandera, un entraînement avec quality gate PR-AUC sur un suivi MLflow local, puis un contrôle de dérive Evidently.
