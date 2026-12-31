# Détection de fraude bancaire en temps réel

Plateforme MLOps de bout en bout pour détecter les transactions bancaires suspectes en moins de 2 secondes.

Le projet couvre la génération reproductible des données, l’ingestion Kafka, le scoring Spark Structured Streaming, le stockage MySQL, le suivi MLflow, l’orchestration Airflow, la détection de dérive Evidently, la supervision Grafana et l’intégration continue GitHub Actions.

## Résumé pour recruteur

Ce projet montre ma capacité à concevoir et livrer une plateforme MLOps complète, de la donnée brute au modèle en production, avec supervision et réentraînement automatique.

**Compétences démontrées** :
- **Ingénierie données** : génération reproductible, validation de schéma (Pandera), versionnement (DVC), découpage temporel anti-fuite.
- **Streaming temps réel** : Kafka + Spark Structured Streaming, latence objectif < 2 s, écriture MySQL.
- **Machine Learning** : Random Forest déséquilibré, optimisation Optuna (PR-AUC), choix de seuil par F1, quality gate avant promotion.
- **MLOps** : MLflow (tracking + registry + alias `@production`), Airflow (détection de dérive + réentraînement), Evidently (drift), DVC.
- **DevOps / conteneurs** : Docker Compose multi-services avec profils, healthchecks, limites mémoire, CI GitHub Actions.
- **Observabilité** : Grafana (débit, alertes, latence, dérive par pays), métriques par micro-batch.
- **Tests** : pytest, validation Pandera, gate PR-AUC, contrôle Evidently en CI.

**Stack** : Python, Kafka, Spark, MySQL, MLflow, Airflow, Grafana, Docker, GitHub Actions, Optuna, Evidently, DVC, Pandera, FastAPI.

## Démonstration rapide

### 1. Installer les dépendances

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pytest -q
```

### 2. Démarrer la plateforme

```bash
docker compose --profile core --profile orchestration up -d --build
```

Services disponibles :

| Interface | Adresse | Accès |
|---|---|---|
| Grafana | http://localhost:3000 | `admin` / `admin` |
| MLflow | http://localhost:5050 | Sans authentification |
| Airflow | http://localhost:8081 | Compte standalone configuré au démarrage |
| Spark UI | http://localhost:4040 | Sans authentification |
| MySQL | `127.0.0.1:3307` | Base `fraud` |

Kafka écoute sur `localhost:9092`.

**Commandes utiles** :

```bash
# Voir l'état des conteneurs
docker compose --profile core --profile orchestration ps

# Suivre les logs d'un service
docker compose logs -f spark

# Arrêter et nettoyer
docker compose --profile core --profile orchestration down
```

### 3. Lancer le scoring temps réel

Dans le conteneur Spark :

```bash
docker exec -d fraud-spark spark-submit \
  --master local[2] \
  --conf spark.jars.ivy=/home/spark/.ivy2 \
  --packages org.apache.spark:spark-sql-kafka-0-10_2.13:4.2.0 \
  /app/src/streaming.py --bootstrap kafka:29092 --trigger "1 second"
```

Depuis l’hôte, publier des transactions :

```bash
.venv/bin/python src/generate.py stream \
  --bootstrap localhost:9092 \
  --rate 20 --max-events 200 --seed 200
```

Pour injecter une dérive après les 80 premières transactions :

```bash
.venv/bin/python src/generate.py stream \
  --bootstrap localhost:9092 \
  --rate 20 --max-events 220 --seed 201 --drift-after 80
```

Les prédictions sont visibles dans MySQL et Grafana. Les pays de dérive sont `BR`, `TR` et `CA` ; les montants élevés sont exprimés en MAD.

## Résultat attendu

- Les prédictions sont écrites dans `fraud.predictions`.
- Les alertes sont identifiées par `alert = 1`.
- Les métriques de chaque micro-batch sont écrites dans `fraud.metrics`.
- Grafana affiche le débit, les alertes, la latence moyenne par rapport à l'objectif de 2 s, le taux d'alerte par pays et les montants signalés par tranche, ainsi que les dernières transactions suspectes.
- Spark charge le modèle enregistré sous `fraud-detector@production`.
- Airflow peut détecter la dérive, déclencher le réentraînement et appliquer le quality gate.
- GitHub Actions exécute les tests, la validation des données, le gate PR-AUC et le contrôle Evidently.

## Architecture

Le schéma d’ensemble du pipeline, des services et de la boucle MLOps est disponible dans [`docs/architecture.md`](docs/architecture.md).

## Fonctionnement du modèle

- Données synthétiques reproductibles : graine `42`, environ 2 % de fraudes.
- Montants en MAD ; pays principal `MA`, avec des pays connus plus des pays de dérive `BR`, `TR`, `CA`.
- Découpage temporel : 70 % entraînement, 15 % validation, 15 % test.
- Random Forest avec `class_weight="balanced_subsample"`.
- Optuna optimise la PR-AUC sur la validation ; le seuil d’alerte est choisi par F1 sur la validation.
- Quality gate : PR-AUC de validation minimale à `0.90` avant promotion `@production` ; le test sert uniquement au reporting.
- Evidently surveille la dérive avec un seuil par défaut de 10 % de colonnes dérivées.
- En cas de dérive, Airflow réentraîne sur le jeu de référence + le lot dérivé validé.

## Documentation détaillée

- [`docs/architecture.md`](docs/architecture.md) : architecture, services, ports, limites mémoire, arborescence et limites du projet.
- [`docs/model.md`](docs/model.md) : données, features, découpage, métriques, seuil, dérive et promotion.
- [`dags/fraud_pipeline.py`](dags/fraud_pipeline.py) : orchestration de la dérive et du réentraînement.
- [`src/`](src/) : génération, validation, entraînement, dérive et streaming.
- [`tests/`](tests/) : tests du générateur, des features, du schéma et de la dérive.

## Données et versionnement

```bash
.venv/bin/python src/generate.py batch \
  --output data/transactions.csv --count 20000 --seed 42

.venv/bin/dvc add data/transactions.csv
.venv/bin/dvc push
```

Le jeu de référence est validé avec Pandera dans `src/schema.py` et suivi par DVC. Les données de dérive sont générées séparément et ne sont pas mélangées à l’entraînement.

## Qualité et intégration continue

```bash
.venv/bin/pytest -q
```

Le workflow GitHub Actions `.github/workflows/ci.yml` exécute les tests, la validation Pandera, l’entraînement, le quality gate PR-AUC et le contrôle de dérive Evidently.
