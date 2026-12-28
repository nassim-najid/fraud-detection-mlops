# Modèle de détection de fraude

## Données et découpage temporel

- Jeu de référence : `data/transactions.csv` (20 000 transactions, graine `42`, ~2,1 % de fraudes), versionné avec DVC.
- Validation du schéma : `src/schema.py` (Pandera) avant tout entraînement.
- Découpage **temporel 70/15/15** (`src/train.py`, `split_temporal`) : les transactions sont triées par date, sans mélange aléatoire, car en production le modèle prédit des transactions futures.

| Jeu | Période | Rôle |
|---|---|---|
| Entraînement (70 %) | 14 000 les plus anciennes | Ajustement du modèle |
| Validation (15 %) | 3 000 suivantes (~115 fraudes) | Réglage Optuna, choix du seuil d'alerte et quality gate |
| Test (15 %) | 3 000 les plus récentes (~52 fraudes) | Évaluation **unique** de reporting (jamais utilisé par le quality gate) |

Le déséquilibre des classes est traité par `class_weight="balanced_subsample"` **uniquement sur le jeu d'entraînement**. Aucune technique de rééchantillonnage n'est appliquée à la validation ou au test.

## Features

`src/features.py` produit une matrice à colonnes fixes partagée à l'identique par l'entraînement et le scoring en flux :

- `amount_log` : `log1p(amount_mad)`
- `amount_ratio_log` : montant relatif à la valeur typique de la catégorie en MAD
- `heure`, `nuit` (22 h – 6 h), `weekend`
- `pays_connu` : indicateur d'appartenance aux pays d'entraînement
- One-hot des pays connus et des marchands

Ces features sont **strictement intrinsèques à chaque transaction** : aucune statistique sur le futur n'est utilisée. Un pays inconnu (dérive) donne `pays_connu = 0` et tous les indicateurs pays à 0 : le modèle continue de produire une probabilité sans erreur de schéma.

## Réglage (Optuna) et seuil d'alerte

`src/tune.py` lance une étude Optuna (TPE, graine `42`, 15 essais) dont l'objectif est la **PR-AUC sur la validation**. Les meilleurs hyperparamètres sont écrits dans `config/best_params.json` ; le seuil maximisant le F1 sur la validation est écrit dans `config/alert_threshold.json` et lu à l'identique par l'entraînement et le job de streaming.

| Paramètre | Valeur retenue |
|---|---|
| `n_estimators` | réglé par Optuna |
| `max_depth` | réglé par Optuna |
| `min_samples_leaf` | réglé par Optuna |
| `max_features` | réglé par Optuna |
| Seuil d'alerte | stocké dans `config/alert_threshold.json` après optimisation sur la validation |

## Métriques et quality gate

La **PR-AUC** est la métrique de référence : avec ~2 % de fraudes, l'accuracy ou la ROC-AUC masqueraient les fausses alertes. Le hasard donne une PR-AUC proche du taux de fraude observé sur le test.

La version **v15** (`fraud-detector`, run `799e21195fd1460180aee422726a6137`) a les métriques suivantes sur le test de 3 000 transactions (52 fraudes) avec le seuil d'alerte 0,27 :

| Métrique | Valeur |
|---|---|
| PR-AUC de test | 1,000 |
| Précision | 1,000 |
| Rappel | 0,981 |
| F1 | 0,990 |
| Matrice de confusion | TN 2 948, FP 0, FN 1, TP 51 |

La **PR-AUC de validation** vaut 1,000 pour v15 (précision, rappel et F1 de validation à 1,000).

Le seuil est configuré dans `config/quality_gate.json` : **PR-AUC de validation minimale = 0,90**. Ce seuil est fixé sous le score de validation de référence (1,00) et n'utilise jamais le test. `src/quality_gate.py` lit `val_pr_auc` du run MLflow et :
- si `val_pr_auc >= 0,90` : promeut la version correspondante vers l'alias `@production` ;
- sinon : conserve `@production` inchangé et retourne un code d'erreur.

Le test n'est évalué qu'une fois, pour le reporting, après le réglage Optuna et du seuil sur la validation. Il n'est jamais utilisé pour choisir les hyperparamètres, le seuil d'alerte ou la promotion.

## Données de dérive et réentraînement

Les données générées avec `--drift` (nouveaux pays non vus à l'entraînement : `BR`, `TR`, `CA`, montants gonflés) couvrent la même fenêtre temporelle que le jeu de référence. Elles ne créent donc pas de dérive artificielle sur `heure`, `nuit` ou `weekend`.

Le DAG Airflow génère un lot courant de 5 000 transactions avec dérive (graine 99), mesure la dérive avec Evidently (`src/drift.py`), puis réentraîne le modèle sur **le jeu de référence + le lot dérivé validé** (`--extra-data`). Le découpage temporel 70/15/15 est appliqué à cet ensemble combiné de 25 000 lignes. Le nouveau modèle est ensuite comparé à l'ancien sur un lot de dérive tenu à part.

## Cycle d'entraînement et de promotion

Le cycle est composé de trois étapes :

1. **Réglage** : `src/tune.py` optimise les hyperparamètres avec Optuna sur la validation et sélectionne le seuil d'alerte.
2. **Entraînement** : `src/train.py` entraîne sur les données les plus anciennes, évalue sur la validation puis sur le test selon le découpage 70/15/15.
3. **Promotion** : `src/quality_gate.py` compare la PR-AUC de validation au seuil configuré avant toute attribution de l'alias `@production`.

Le scoring en flux charge le modèle via `models:/fraud-detector@production` et lit le seuil depuis `config/alert_threshold.json`. Lorsqu'une nouvelle version est promue, le job de streaming la recharge au redémarrage.

## Limite connue

Dans ce projet synthétique, le label `is_fraud` accompagne chaque transaction et permet l'entraînement, l'évaluation hors ligne et le suivi de dérive. Dans un système bancaire réel, ce label ne serait connu qu'après confirmation de la fraude ou du cas normal (confirmation client, analyse, contestation) et ne devrait pas être utilisé comme feature au moment du scoring.
