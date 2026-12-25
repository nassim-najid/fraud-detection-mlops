# Architecture — Détection de fraude bancaire en temps réel

> Objectif : produire une alerte de fraude sur un flux de transactions en moins de 2 secondes, avec un modèle de production versionné, contrôlé et réentraînable.
> Stack 100 % open source, déployée par **Docker Compose**.

## 1. Vue d'ensemble

Le schéma distingue deux volets : le **traitement du flux et des données** (ingestion, streaming, stockage, orchestration) et le **travail sur le modèle** (validation, entraînement, registre, dérive).

```mermaid
%%{init: {'flowchart': {'nodeSpacing': 16, 'rankSpacing': 22}}}%%
flowchart TB
    subgraph SRC["Source de données"]
        GEN["generate.py<br/>seed 42 · --drift"]
        CSV["transactions.csv<br/>DVC"]
    end

    subgraph BD["Pipeline Big Data"]
        KAFKA["Kafka KRaft<br/>topic: transactions"]
        SPARK["Spark Streaming<br/>trigger 1 s · scoring"]
        MYSQL[("MySQL 8.4<br/>predictions · metrics")]
        AIR["Airflow<br/>DAG dérive + réentraînement"]
    end

    subgraph ML["Modèle & surveillance"]
        PAND["Pandera<br/>schéma"]
        TRAIN["train.py<br/>PR-AUC"]
        MLFLOW["MLflow<br/>@production"]
        GATE["quality_gate.py<br/>PR-AUC >= seuil"]
        EVID["Evidently<br/>dérive"]
    end

    subgraph OBS["Supervision & CI"]
        GRAF["Grafana<br/>débit · alertes · latence"]
        CI["GitHub Actions<br/>tests · quality gate"]
    end

    GEN -->|"batch"| CSV --> PAND --> TRAIN
    GEN -->|"flux"| KAFKA --> SPARK --> MYSQL --> GRAF
    TRAIN --> MLFLOW --> GATE -->|"promotion"| MLFLOW
    MLFLOW -->|"charge @production"| SPARK
    GEN -->|"lot courant"| EVID -->|"alerte"| AIR --> TRAIN
    CSV -.->|"référence"| EVID
    CI --> PAND
    CI --> GATE
```

## 2. Contrat de données

Le générateur produit des transactions synthétiques reproductibles (graine `42`), avec un taux de fraude volontairement faible (~2 %) pour créer un **déséquilibre de classes** :

| Champ | Type | Description |
|---|---|---|
| `transaction_id` | string | Identifiant unique |
| `timestamp` | datetime | Horodatage de la transaction |
| `amount_mad` | float | Montant (MAD) |
| `marchand` | string | Catégorie / marchand |
| `pays` | string | Pays de la transaction |
| `heure` | int | Heure extraite (0–23) |
| `is_fraud` | int | Vérité terrain synthétique, utilisée pour l'évaluation offline et le suivi de la dérive |

**Mode dérive (`--drift`)** : apparition de pays absents de l'entraînement et hausse marquée des montants.

## 3. Services, versions, ports et limites mémoire

Les services sont regroupés en **profils Compose** afin de démarrer uniquement les composants nécessaires. Chaque conteneur dispose d'une limite mémoire explicite.

| Service | Image | Port | Limite mémoire | Profil |
|---|---|---|---|---|
| Kafka (KRaft, noeud unique) | `apache/kafka:3.9.0` | 9092 | 900 Mo | `core` |
| Spark (driver `local[2]`) | `apache/spark:4.2.0` + image custom | 4040 | 1 400 Mo | `core` |
| MySQL | `mysql:8.4` | 3307 (interne 3306) | 700 Mo | `core` |
| MLflow | `ghcr.io/mlflow/mlflow:v2.22.0` | 5050 (interne 5000) | 400 Mo | `core` |
| Grafana | `grafana/grafana:11.5.0` | 3000 | 250 Mo | `core` |
| Airflow (LocalExecutor, SQLite) | `apache/airflow:2.10.5` + image custom | 8081 | 900 Mo | `orchestration` |

Les ports exposés sur l'hôte sont **9092, 4040, 3307, 5050, 3000 et 8081** ; les ports internes des conteneurs restent standards.

Choix techniques :
- **Spark 4.2.0** : image custom ajoutant `mlflow`, `scikit-learn`, `pandas`, `pyarrow`, `pymysql` pour charger `@production` et écrire dans MySQL.
- **MLflow** : backend SQLite + artifacts locaux (`./mlartifacts`) ; Model Registry et alias `@production` sans serveur externe.
- **DVC** : remote **local** (`../dvc_store`), aucun compte externe.
- **Grafana** : source de données MySQL directe.

## 4. Scénario de dérive et réentraînement

```mermaid
%%{init: {'sequence': {'diagramMarginX': 30, 'actorMargin': 45, 'messageMargin': 30}}}%%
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
    E->>E: compare référence vs lot courant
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

La dérive est injectée **manuellement** via `--drift`, de façon contrôlée. Le DAG Airflow (`dags/fraud_pipeline.py`) génère un lot courant, lance le `drift check` Evidently (`src/drift.py`, code `2` si la part de colonnes dérivées dépasse `--drift-share`) puis réentraîne et applique le quality gate de façon conditionnelle.

## 5. Quality gate

- **Métrique** : **PR-AUC** (Area Under Precision-Recall Curve), pertinente pour un taux de fraude d'environ 2 %.
- **Seuil** : déterminé à partir du run de référence, puis figé et documenté.
- **Action** : promotion de l'alias `@production` uniquement si `PR-AUC >= seuil` ; sinon le modèle en production reste inchangé.
- **Latence** : trigger micro-batch de **1 s** + mesure de la latence de bout en bout (génération → écriture MySQL) exposée dans Grafana.

## 6. Organisation du dépôt

| Chemin | Contenu |
|---|---|
| `src/` | Code Python principal : génération des transactions, validation Pandera, construction des features, tuning, entraînement, quality gate, détection de dérive, streaming Spark et accès MySQL |
| `dags/` | DAG Airflow orchestrant la génération d'un lot, Evidently, le réentraînement conditionnel et le quality gate |
| `infra/` | Définitions Docker Compose, images custom Spark/Airflow, dépendances Spark/Airflow et schéma SQL MySQL |
| `dashboards/` | Provisionnement Grafana et requêtes du tableau de bord temps réel |
| `config/` | Hyperparamètres, seuil d'alerte, seuil de qualité et paramètres versionnés du modèle |
| `data/` | Jeu de données de référence suivi par DVC ; le fichier CSV est conservé localement et son fichier `.dvc` est suivi par Git |
| `tests/` | Tests pytest couvrant la génération, le schéma, les features, la dérive et les fonctions du pipeline |
| `docs/` | Documentation d'architecture et de modélisation |
| `.github/workflows/` | Workflow GitHub Actions exécutant les tests, la validation des données, l'entraînement et les contrôles qualité/dérive |

À la racine du dépôt :

- `README.md` décrit l'installation, les commandes principales et les usages opérationnels.
- `docker-compose.yml` centralise les services, profils, ports et limites mémoire.
- `requirements.txt` fixe les dépendances Python locales.
- `pytest.ini` configure la découverte des tests.
- `.dvc/` et `.dvcignore` configurent le versionnement des données avec DVC.
- `.gitignore` exclut les données locales volumineuses, les artefacts MLflow, les logs, checkpoints et rapports générés.

## 7. Hypothèses et limites

- Données **entièrement synthétiques** : aucune donnée bancaire réelle, aucune donnée personnelle.
- Dans ce projet synthétique, le label `is_fraud` accompagne chaque transaction et permet l'entraînement, l'évaluation hors ligne et le suivi de dérive. Dans un système réel, ce label ne serait connu qu'après confirmation de la fraude ou du cas normal (confirmation client, analyse, contestation) et ne devrait pas être utilisé comme feature au moment du scoring.
- Le scoring repose sur un micro-batch Spark de 1 s : compromis entre latence < 2 s et simplicité opérationnelle.
