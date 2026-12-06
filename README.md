<h1 align="center">Financial Transaction Fraud Detection Under Class Imbalance</h1>

<p align="center">
  Detecting rare fraudulent transactions with leakage-free evaluation and an adjustable alert threshold.
</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.10+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/license-MIT-green.svg" alt="License">
  <img src="https://img.shields.io/badge/models-LogReg%20%7C%20BRF%20%7C%20XGBoost%20%7C%20CatBoost-orange.svg" alt="Models">
  <img src="https://img.shields.io/badge/status-in%20progress-yellow.svg" alt="Status">
</p>

<p align="center">
  <img src="assets/console_demo.gif" width="700" alt="Transaction-risk console demo">
</p>

## Contents
- [Overview](#-overview)
- [Research Question](#-research-question)
- [Data](#-data)
- [Methodology](#-methodology)
- [Results](#-results)
- [Transaction-Risk Console](#-transaction-risk-console)
- [Getting Started](#-getting-started)
- [Project Structure](#-project-structure)
- [Limitations and Ethics](#-limitations-and-ethics)
- [References](#-references)
- [License](#-license)

## Overview

Fraudulent transactions are rare, costly, and easy to miss. In real payment data, fraud often makes up well under 1% of all transactions, so a model that predicts "not fraud" every time looks highly accurate while catching nothing.

This project builds and compares supervised models for fraud detection on severely imbalanced data. It follows a strict evaluation protocol with chronological splits and training-only resampling, and ends with an interactive console where the alert threshold can be adjusted and its consequences inspected.

## Research Question

> **How should the decision threshold balance missed fraud against false positives?**

A missed fraud costs money and trust. A false alarm costs analyst time and annoys legitimate customers. We study this trade-off using PR-AUC, precision at a fixed alert budget, and cost-sensitive thresholds.

## Data

| Dataset | Source | Notes |
|---------|--------|-------|
| IEEE-CIS Fraud Detection | [Kaggle](https://www.kaggle.com/c/ieee-fraud-detection) | Real e-commerce transactions with a time offset column (`TransactionDT`) |
| Credit Card Fraud Detection | [Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) | European card transactions over two days, with anonymized PCA features |

Target definition, label quality, and all assumptions are documented in [`docs/data_documentation.md`](docs/data_documentation.md).

> Raw data is **not** stored in this repository because of size and license restrictions. See [Getting Started](#-getting-started) for download instructions.

## Methodology

**Models**

| Role | Model |
|------|-------|
| Baseline | Logistic Regression |
| Competing | Balanced Random Forest |
| Competing | XGBoost |
| Competing | CatBoost |

**Experimental protocol**
- **Strictly chronological splits.** Train on the past, validate and test on the future, to mimic deployment and avoid temporal leakage.
- **Resampling on training data only.** Validation and test sets keep the true class distribution.
- **Fixed random seeds** and a documented split protocol in [`docs/split_protocol.md`](docs/split_protocol.md).

**Evaluation**
- PR-AUC as the main ranking metric
- Precision at a fixed alert budget (for example, top 0.5% of transactions flagged)
- Cost-sensitive threshold selection using a configurable cost for missed fraud versus false alarms
- F1 and confusion matrices at the chosen threshold

The final model is selected based on these comparisons, and the choice is justified in the report.

## Results

> Results will be added once experiments are complete.

| Model | PR-AUC | F1 | Precision @ alert budget | Expected cost |
|-------|--------|----|--------------------------|---------------|
| Logistic Regression | TBD | TBD | TBD | TBD |
| Balanced Random Forest | TBD | TBD | TBD | TBD |
| XGBoost | TBD | TBD | TBD | TBD |
| CatBoost | TBD | TBD | TBD | TBD |


Error analysis and additional figures are in [`figures/`](figures/) and the report.

## Transaction-Risk Console

An interactive console scores transactions and lets you move the alert threshold to see how alerts, missed fraud, and false positives change.


## Getting Started


## Project Structure

```
├── assets/            # demo GIF and video
├── data/              # raw data (not tracked), see data/README.md
├── docs/              # data documentation and split protocol
├── figures/           # PR curves, confusion matrices, error analysis
├── models/            # trained models (not tracked)
├── notebooks/         # exploration and analysis
├── src/               # preprocessing, training, evaluation, console
├── config.yaml
├── requirements.txt
└── README.md
```

## Limitations and Ethics

- **Representativeness.** Both datasets are public benchmarks from specific time periods and regions, and may not reflect other markets or current fraud patterns.
- **Label quality.** Fraud labels are often delayed or incomplete, since undetected fraud appears as "legitimate".
- **Bias.** Models may learn patterns that correlate with demographics or geography. Flagging more legitimate transactions for some groups would be a real harm.
- **Anonymized features.** The Credit Card dataset uses PCA-transformed features, which limits interpretability.
- **Licenses and privacy.** Datasets are used under their respective Kaggle terms and are not redistributed here.
- **Deployment.** Results come from offline experiments and are **not real-world field validation**. A production system would need monitoring, drift detection, and human review.


## References



## License

Code is released under the [MIT License](LICENSE). Datasets are subject to their own licenses.

## Team
