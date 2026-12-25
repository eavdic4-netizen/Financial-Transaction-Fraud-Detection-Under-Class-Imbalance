# Financial Transaction Fraud Detection Under Class Imbalance

Detecting rare fraudulent transactions with a chronological evaluation protocol and an adjustable alert threshold. Course project, MLST 2026/2027.

## Research question

> **How does the decision threshold balance missed fraud against false alarms?**

A missed fraud costs money, while a false alarm costs analyst time and affects legitimate customers.

## Data

[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection): 590,540 real e-commerce transactions, about 3.5% of them fraudulent. The raw data is not stored in this repository. See [data/README.md](data/README.md).

## Methodology

- **Models:** Logistic Regression (baseline), Balanced Random Forest, XGBoost, CatBoost
- **Split:** strictly chronological, 70% train / 15% validation / 15% test
- **Resampling:** training set only; validation and test keep the true class distribution
- **Model and threshold selection:** validation set only; the test set is used once, at the end
- **Metrics:** PR-AUC (primary), F1, confusion matrix, precision and recall at a fixed alert budget, simulated cost
