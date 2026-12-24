# Architecture — Détection de fraude bancaire en temps réel

> Objectif : produire une alerte de fraude sur un flux de transactions en moins de 2 secondes, avec un modèle de production versionné, contrôlé et réentraînable.
> Stack 100 % open source, déployée par **Docker Compose** sur Ubuntu 24.04 (8 Go RAM).
> Dépôt privé, sans dépendance à un service cloud payant.

## 1. Vue d'ensemble

Le schéma distingue deux volets : le **traitement du flux et des données** (ingestion, streaming, stockage, orchestration) et le **travail sur le modèle** (validation, entraînement, registre, dérive).

```mermaid
flowchart LR
    subgraph SRC["Source de données"]
        GEN["generate.py<br/>--seed 42 [--drift]<br/>montant, marchand, pays, heure"]
        CSV["data/transactions.csv<br/>DVC (remote local)"]
    end

    subgraph BD["Pipeline Big Data"]
        KAFKA["Kafka KRaft<br/>topic: transactions"]
        SPARK["Spark Structured Streaming<br/>trigger 1 s · scoring"]
        MYSQL[("MySQL 8.4<br/>predictions · alerts · metrics")]
        AIR["Airflow<br/>DAG réentraînement + drift check"]
    end

    subgraph ML["Modèle & surveillance"]
        PAND["Pandera<br/>validation du schéma"]
        TRAIN["train.py<br/>RF / GBT · PR-AUC"]
        MLFLOW["MLflow Tracking + Registry<br/>alias @production"]
        GATE["quality_gate.py<br/>PR-AUC >= seuil"]
        EVID["Evidently<br/>détection de dérive"]
    end

    subgraph OBS["Surveillance & alertes"]
        GRAF["Grafana<br/>débit · alertes · latence"]
        CI["GitHub Actions<br/>tests · Pandera · quality gate"]
    end

    GEN -->|"mode batch"| CSV
    GEN -->|"mode flux"| KAFKA
    CSV --> PAND --> TRAIN
    TRAIN -->|"run + métriques"| MLFLOW
    MLFLOW --> GATE -->|"promotion"| MLFLOW
    MLFLOW -->|"charge @production"| SPARK
    KAFKA --> SPARK --> MYSQL --> GRAF
    MYSQL -->|"fenêtre récente"| EVID
    EVID -->|"alerte"| AIR
    AIR -->|"réentraîne si dérive"| TRAIN
    CI --> PAND
    CI --> GATE
```

## 2. Contrat de données

Le générateur produit des transactions synthétiques reproductibles (graine `42`), avec un taux de fraude volontairement faible (~2 %) pour créer un **déséquilibre de classes** :

| Champ | Type | Description |
|---|---|---|
| `transaction_id` | string | Identifiant unique |
| `timestamp` | datetime | Horodatage de la transaction |
| `amount` | float | Montant (EUR) |
| `marchand` | string | Catégorie / marchand |
| `pays` | string | Pays de la transaction |
| `heure` | int | Heure extraite (0–23) |
| `is_fraud` | int | Vérité terrain synthétique, utilisée pour l'évaluation offline et le suivi de la dérive |

**Mode dérive (`--drift`)** : apparition de pays absents de l'entraînement et hausse marquée des montants.

## 3. Services, versions, ports et budget mémoire

Les services sont regroupés en **profils Compose** pour ne jamais dépasser le budget RAM de la machine (~8 Go au total).

| Service | Image | Port | RAM plafond | Profil |
|---|---|---|---|---|
| Kafka (KRaft, noeud unique) | `apache/kafka:3.9.0` | 9092 | 900 Mo | `core` |
| Spark (driver `local[2]`) | `apache/spark:4.2.0` + image custom | 4040 | 1 400 Mo | `core` |
| MySQL | `mysql:8.4` | 3307 (interne 3306) | 700 Mo | `core` |
| MLflow | `ghcr.io/mlflow/mlflow:v2.22.0` | 5050 (interne 5000) | 400 Mo | `core` |
| Grafana | `grafana/grafana:11.5.0` | 3000 | 250 Mo | `core` |
| Airflow (LocalExecutor, SQLite) | `apache/airflow:2.10.5` + image custom | 8081 | 900 Mo | `orchestration` |

**Total cœur ≈ 3,65 Go**, **+0,9 Go** avec Airflow. Les ports hôte **5000, 3306 et 8080 sont évités** (déjà utilisés sur la machine) ; les ports internes des conteneurs restent standards.

Choix techniques :
- **Spark 4.2.0** : image custom ajoutant `mlflow`, `scikit-learn`, `pandas`, `pyarrow`, `pymysql` pour charger `@production` et écrire dans MySQL.
- **MLflow** : backend SQLite + artifacts locaux (`./mlartifacts`) ; Model Registry et alias `@production` sans serveur externe.
- **DVC** : remote **local** (`../dvc_store`), aucun compte externe.
- **Grafana** : source de données MySQL directe.

## 4. Scénario de dérive et réentraînement

```mermaid
sequenceDiagram
    participant G as generate.py --drift
    participant K as Kafka
    participant S as Spark Streaming
    participant M as MySQL
    participant E as Evidently (Airflow)
    participant T as train.py + quality_gate
    participant R as MLflow Registry

    G->>K: nouveaux pays + montants élevés
    K->>S: transactions
    S->>M: prédictions / alertes / latence
    E->>M: lit référence vs fenêtre récente
    E-->>E: dataset_drift = true
    E->>T: déclenche réentraînement
    T->>R: nouveau run + PR-AUC
    alt PR-AUC >= seuil
        T->>R: promeut alias @production
        S->>R: recharge @production au redémarrage
    else PR-AUC < seuil
        T-->>R: conserve @production précédent
    end
```

La dérive est injectée **manuellement** via `--drift`, de façon contrôlée. Le DAG Airflow combine réentraînement planifié et `drift check` Evidently, avec réentraînement conditionnel si l'alerte se déclenche.

## 5. Quality gate

- **Métrique** : **PR-AUC** (Area Under Precision-Recall Curve), pertinente pour un taux de fraude d'environ 2 %.
- **Seuil** : déterminé à partir du run de référence, puis figé et documenté.
- **Action** : promotion de l'alias `@production` uniquement si `PR-AUC >= seuil` ; sinon le modèle en production reste inchangé.
- **Latence** : trigger micro-batch de **1 s** + mesure de la latence de bout en bout (génération → écriture MySQL) exposée dans Grafana.

## 6. Couverture fonctionnelle

La documentation présente deux volets — **Pipeline Big Data** et **Modèle et suivi** — sans découpage du code selon ces volets : les scripts sont rangés par fonction (`src/`, `dags/`, `infra/`, `dashboards/`, `.github/workflows/`).

| Volet | Éléments couverts |
|---|---|
| Pipeline Big Data | Génération reproductible, ingestion Kafka, streaming Spark, stockage MySQL, orchestration Airflow, versionnement DVC |
| Modèle et suivi | Validation Pandera, features, entraînement, PR-AUC, quality gate, registre MLflow, détection de dérive Evidently |
| Exploitation | Dashboards Grafana, mesures de latence, intégration continue |

## 7. Hypothèses et limites

- Données **entièrement synthétiques** : aucune donnée bancaire réelle, aucune donnée personnelle.
- Le label `is_fraud` est présent dans le flux pour l'évaluation et le contrôle de dérive ; dans un système réel il ne serait pas disponible au moment du scoring (à documenter dans `docs/model.md`).
- Le scoring repose sur un micro-batch Spark de 1 s : compromis entre latence < 2 s et simplicité opérationnelle.
