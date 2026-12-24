# Modèle de détection de fraude

## Données et découpage

- Jeu de référence : `data/transactions.csv` (20 000 transactions, graine `42`, ~2,1 % de fraudes), versionné avec DVC.
- Validation du schéma : `src/schema.py` (Pandera) avant tout entraînement.
- Découpage **temporel** : 80 % des transactions les plus anciennes pour l'entraînement, 20 % les plus récentes pour l'évaluation. Cela évite toute fuite entre le passé et le futur et reproduit les conditions de mise en production.

## Features

`src/features.py` produit une matrice à colonnes fixes partagée à l'identique par l'entraînement et le scoring en flux :

- `amount_log` : `log1p(amount)`
- `heure`, `nuit` (22 h – 6 h), `weekend`
- `pays_connu` : indicateur de appartenance aux pays d'entraînement
- One-hot des pays connus et des marchands

Un pays inconnu (dérive) donne `pays_connu = 0` et tous les indicateurs pays à 0 : le modèle continue de produire une probabilité sans erreur de schéma.

## Choix du modèle et métrique

Deux classifieurs ont été comparés sur le même découpage, avec `class_weight` adapté au déséquilibre pour Random Forest :

| Modèle | PR-AUC | ROC-AUC | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Random Forest | 0,8894 | 0,9968 | 0,6792 | 0,9231 | 0,7826 |
| **HistGradientBoosting** (retenu) | **0,9109** | **0,9973** | **0,8333** | **0,8333** | **0,8333** |

La **PR-AUC** est la métrique de référence : avec ~2 % de fraudes, l'accuracy ou la ROC-AUC masqueraient les fausses alertes. Le hasard donne une PR-AUC égale au taux de fraude (0,0195 sur ce jeu), contre 0,9109 pour le modèle retenu.

Seuil de décision pour l'alerte : `0,5` sur la probabilité prédite.

## Quality gate et promotion

Le seuil est configuré dans `config/quality_gate.json` : **PR-AUC minimale = 0,88** (environ 3 points sous le run de référence). Il laisse une marge pour absorber une dérive modérée tout en bloquant une dégradation sensible.

`src/quality_gate.py` lit la métrique du run MLflow et :
- si `PR-AUC >= 0,88` : promeut la version correspondante vers l'alias `@production` ;
- sinon : conserve l'alias `@production` inchangé et retourne un code d'erreur.

Run de référence promu : `fraud-detector` version **2** (`f85512b16bda457798869e9849418a83`).

## Commandes

```bash
# Entraînement, suivi MLflow et enregistrement du modèle
.venv/bin/python src/train.py --model hgb --run-name ma-session

# Contrôle qualité et promotion @production
.venv/bin/python src/quality_gate.py --run-id <RUN_ID>
```

Le scoring en flux charge le modèle via `models:/fraud-detector@production`. Lorsqu'une nouvelle version est promue, le job de streaming la recharge au redémarrage.

## Limite connue

Le jeu de données étant synthétique, le label `is_fraud` accompagne aussi les transactions du flux : il sert à évaluer le comportement en production et à piloter le contrôle de dérive. Dans un système bancaire réel, ce label n'est pas disponible au moment du scoring ; seul le score serait émis immédiatement.
