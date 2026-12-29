# Architecture — Détection de fraude bancaire en temps réel

> Objectif : produire une alerte de fraude sur un flux de transactions en moins de 2 secondes, avec un modèle de production versionné, contrôlé et réentraînable.
> Stack 100 % open source, déployée par **Docker Compose**.

## 1. Vue d'ensemble

Le schéma distingue deux volets : le **traitement du flux et des données** (ingestion, streaming, stockage, surveillance) et le **cycle MLOps du modèle** (validation, entraînement, registre, suivi de dérive).

```mermaid
flowchart LR
    G["Générateur<br/>seed 42 · dérive"] --> K["Kafka"]
    K --> S["Spark Streaming"]
    S --> M[("MySQL<br/>prédictions · métriques")]
    M --> GA["Grafana"]

    G -->|jeu de référence| D["DVC · Pandera"]
    D --> T["Train + Optuna"]
    T --> ML["MLflow<br/>@production"]
    ML -->|modèle| S

    E["Evidently"] -->|dérive| A["Airflow"]
    A -->|réentraînement| T
    G -->|lot courant| E
    CI["GitHub Actions"] --> T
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
| Airflow (SequentialExecutor, SQLite) | `apache/airflow:2.10.5` + image custom | 8081 | 900 Mo | `orchestration` |

Les ports exposés sur l'hôte sont **9092, 4040, 3307, 5050, 3000 et 8081** ; les ports internes des conteneurs restent standards.

Choix techniques :
- **Spark 4.2.0** : image custom ajoutant `mlflow`, `scikit-learn`, `pandas`, `pyarrow`, `pymysql` pour charger `@production` et écrire dans MySQL.
- **MLflow** : backend SQLite + artifacts locaux (`./mlartifacts`) ; Model Registry et alias `@production` sans serveur externe.
- **DVC** : remote **local** (`../dvc_store`), aucun compte externe.
- **Grafana** : source de données MySQL directe.

## 4. Scénario de dérive et réentraînement

```mermaid
sequenceDiagram
    participant G as Générateur
    participant E as Evidently
    participant A as Airflow
    participant T as Entraînement
    participant ML as MLflow

    G->>E: lot courant
    E->>E: compare avec le jeu de référence
    E->>A: dérive détectée
    A->>T: déclenche le réentraînement
    T->>ML: nouvelle PR-AUC
    alt PR-AUC >= seuil
        ML->>ML: promeut @production
    else PR-AUC < seuil
        ML->>ML: conserve le modèle actuel
    end
```

La dérive est injectée **manuellement** via `--drift`, de façon contrôlée. Le lot généré garde la même fenêtre temporelle que le jeu de référence : seuls les pays inconnus et les montants gonflés changent. Le DAG Airflow (`dags/fraud_pipeline.py`) génère un lot courant, lance le `drift check` Evidently (`src/drift.py`, code `2` si la part de colonnes dérivées dépasse `--drift-share`), puis réentraîne sur le jeu de référence + le lot dérivé (`--extra-data`) et applique le quality gate de façon conditionnelle.

## 5. Quality gate

- **Métrique** : **PR-AUC de validation** (Area Under Precision-Recall Curve), pertinente pour un taux de fraude d'environ 2 %.
- **Seuil** : 0,90, fixé sous le score de validation de référence (1,00). Le test n'est jamais utilisé pour la promotion.
- **Action** : promotion de l'alias `@production` uniquement si `PR-AUC de validation >= 0,90` ; sinon le modèle en production reste inchangé.
- **Latence** : trigger micro-batch de **1 s** + mesure de la latence de bout en bout (émission → écriture MySQL) exposée dans Grafana. Les latences négatives ne sont pas ramenées à 0.

## 6. Organisation du dépôt

| Chemin | Contenu |
|---|---|
| `src/` | Code Python principal : génération des transactions, validation Pandera, construction des features, tuning, entraînement, quality gate, détection de dérive, streaming Spark et accès MySQL |
| `dags/` | DAG Airflow orchestrant la génération d'un lot, Evidently, le réentraînement conditionnel et le quality gate |
| `infra/` | Définitions Docker Compose, images custom Spark/Airflow, dépendances Spark/Airflow et schéma SQL MySQL |
| `dashboards/` | Provisionnement Grafana : débit, alertes, latence moyenne et objectif, taux d'alerte par pays et tranches de montants |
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
