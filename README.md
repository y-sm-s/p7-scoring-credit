# Scoring crédit — Modèle de prédiction du risque de défaut

Projet 7 — Formation Data Scientist, OpenClassrooms

---

## Contexte métier

"Prêt à dépenser" est une société de crédit à la consommation qui souhaite accorder des prêts à des personnes ayant peu ou pas d'historique de crédit. L'objectif est de prédire la probabilité qu'un client soit en défaut de remboursement, à partir de données financières et comportementales.

La décision d'accord ou de refus s'appuie sur une **fonction de coût métier asymétrique** : un faux négatif (client défaillant accepté) est 10 fois plus coûteux qu'un faux positif (bon client refusé). Le seuil de décision est donc optimisé sur ce coût réel, et non fixé à 0,5.

---

## Données

Source : [Home Credit Default Risk — Kaggle](https://www.kaggle.com/competitions/home-credit-default-risk/data)

Le jeu de données n'est pas inclus dans ce dépôt. Téléchargez-le depuis Kaggle et placez les fichiers CSV dans `data/raw/` avant d'exécuter le notebook de modélisation.

---

## Méthodologie

1. **EDA** : analyse des distributions, gestion des valeurs manquantes, déséquilibre des classes (cible : ~8% de défauts)
2. **Feature engineering** : agrégation de 7 tables sources, sélection des variables
3. **Modélisation avec MLflow** : benchmark Régression logistique, Random Forest, LightGBM ; suivi des expériences (AUC, coût métier, seuil optimal)
4. **Rééquilibrage** : SMOTE (stratégie 0,3) pour gérer le déséquilibre des classes
5. **Optimisation du seuil** : minimisation du coût métier (FN × 10 + FP × 1)
6. **Interprétabilité** : SHAP global (importance des features) et local (explication individuelle par client)
7. **Data drift** : surveillance avec Evidently (data drift report, data quality report)
8. **Déploiement** : API FastAPI + dashboard Streamlit + CI/CD GitHub Actions

---

## Résultats

| Version | AUC | Coût métier | Seuil optimal |
|---|---|---|---|
| Baseline (seuil 0,5) | 0,777 | 48 473 | 0,50 |
| Baseline (seuil optimal) | — | 30 879 | 0,098 |
| LightGBM v3 | 0,784 | 30 449 | 0,080 |
| **LightGBM v4 (final)** | **0,785** | **30 173** | **0,096** |

- Gain sur le coût métier vs baseline : **-38% (-18 300 unités)**
- Business accuracy : **71,6%**
- Le seuil de décision final (0,096) reflète l'asymétrie du coût métier

---

## Architecture

```
Client → Streamlit Dashboard → FastAPI → LightGBM model → Décision + probabilité
                                    ↓
                              Evidently (data drift monitoring)
```

---

## Stack technique

- Python 3.10
- LightGBM, scikit-learn, imbalanced-learn (SMOTE)
- MLflow (tracking des expériences)
- SHAP (interprétabilité)
- Evidently (data drift)
- FastAPI + Uvicorn (API REST)
- Streamlit (dashboard interactif)
- pytest (tests unitaires)
- GitHub Actions (CI/CD)

---

## Structure du projet

```
p7-scoring-credit/
├── api/
│   ├── app.py              # Endpoints FastAPI (health check, /predict)
│   ├── predict.py          # Logique de prédiction + seuil métier
│   └── model_loader.py     # Chargement des artefacts du modèle
├── model/
│   ├── final_model.pkl     # Modèle LightGBM entraîné
│   ├── imputer.pkl         # Imputer pour les valeurs manquantes
│   ├── seuil_optimal.pkl   # Seuil de décision calibré
│   ├── features_list.txt   # Liste des features attendues par le modèle
│   └── metadata.json       # Métriques et hyperparamètres du modèle final
├── streamlit_app/
│   ├── app_streamlit.py    # Dashboard interactif
│   └── data/               # Données d'exemple et config
├── notebooks/
│   ├── 01_modelisation_mlflow.ipynb        # EDA, feature engineering, benchmark MLflow
│   ├── 02_data_drift_evidently.ipynb       # Surveillance de la dérive des données
│   ├── 03_dashboard_data_preparation.ipynb # Préparation des données pour le dashboard
│   └── 04_test_api.ipynb                   # Tests manuels de l'API
├── tests/
│   └── test_api.py         # Tests unitaires pytest (6 cas de test)
├── reports/
│   ├── data_drift_report.html
│   ├── data_quality_report.html
│   ├── drift_individual_features.html
│   └── presentation.pdf
├── .github/workflows/
│   └── deploy.yml          # Pipeline CI/CD
├── requirements.txt
└── README.md
```

---

## Installation et lancement

```bash
git clone https://github.com/<votre-username>/p7-scoring-credit.git
cd p7-scoring-credit
pip install -r requirements.txt
```

**Lancer l'API :**

```bash
uvicorn api.app:app --reload
# API disponible sur http://localhost:8000
# Documentation Swagger : http://localhost:8000/docs
```

**Lancer le dashboard Streamlit :**

```bash
streamlit run streamlit_app/app_streamlit.py
```

**Lancer les tests :**

```bash
pytest tests/
```
