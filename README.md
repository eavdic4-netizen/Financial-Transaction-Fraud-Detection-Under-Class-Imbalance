<div align="center">

# Financial Transaction Fraud Detection Under Class Imbalance

### *How should a decision threshold balance missed fraud and false alarms when fraud is rare?*

[![Python](https://img.shields.io/badge/Python-3.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.6.1-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-3.4.1-189AB4)](https://xgboost.ai/)
[![CatBoost](https://img.shields.io/badge/CatBoost-1.2.10-FFCC00)](https://catboost.ai/)
[![Open in Colab](https://img.shields.io/badge/Open%20in-Colab-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/eavdic4-netizen/Financial-Transaction-Fraud-Detection-Under-Class-Imbalance/blob/main/notebooks/01_data_split_baseline.ipynb)
[![License: MIT](https://img.shields.io/badge/Code%20licence-MIT-green.svg)](LICENSE)
[![Status](https://img.shields.io/badge/Status-Educational%20prototype-blue)](#limitations-and-ethics)

**Machine Learning: Supervised Techniques (MLST) | Project 07 | Academic Year 2026/2027**

[Overview](#overview) | [Results](#main-results) | [Console](#transaction-risk-console) | [Quick start](#quick-start) | [Structure](#repository-structure) | [Report](reports/MLST_Project07_Fraud_Detection_Report.pdf)

</div>

> [!IMPORTANT]
> **Educational prototype.** This project uses historical data and **simulated** costs. It is **not** an operational financial decision system and is **not** a validation in a real payment environment.

---

## Table of contents

- [Overview](#overview)
- [Key ideas in plain English](#key-ideas-in-plain-english)
- [Data](#data)
- [Method](#method)
- [Main results](#main-results)
- [Transaction-risk console](#transaction-risk-console)
- [Repository structure](#repository-structure)
- [Quick start](#quick-start)
- [Reproducibility](#reproducibility)
- [Limitations and ethics](#limitations-and-ethics)
- [References](#references)
- [Team](#team)
- [Licence](#licence)

---

## Overview

When you pay online, the payment company must quickly decide whether a transaction looks honest or fraudulent. Fraud is **rare**: in our data only about **3.5 in 100** transactions are fraudulent. That makes the task surprisingly tricky:

- A "model" that says *"everything is fine"* is **96.5% accurate** and catches **zero** fraud, so accuracy is misleading.
- A real model does not block payments alone. It gives each transaction a **risk score**, and a **threshold** decides which ones go to a human analyst.
- Choosing that threshold is a trade-off:

| Threshold | You get | But |
|---|---|---|
| **Too high** | Few, very precise alerts | Many frauds slip through (money lost) |
| **Too low** | Almost all fraud caught | Analysts drown in false alarms; honest customers get annoyed |

**Research question:** *How should the decision threshold balance missed fraud (false negatives) against false alarms (false positives)?*

**Short answer:** the threshold should be set by the constraint that actually limits the business, either **review capacity** (alert budget) or the **cost of errors**. It should never be left at the default 0.5.

<details>
<summary><b>What we built (click to expand)</b></summary>

<br>

- A strictly **chronological** train / validation / test split (no peeking at the future)
- A **leakage-free** preprocessing pipeline
- A logistic-regression **baseline** plus three tree ensembles: **Balanced Random Forest, XGBoost, CatBoost**
- A comparison of imbalance strategies: class weights, undersampling, SMOTE, and combinations
- **Probability calibration** and **eight threshold policies**, plus a cost-based expected-cost rule
- Model explanations with **permutation importance** and **TreeSHAP**
- An offline **transaction-risk console** with an adjustable alert threshold

</details>

## Key ideas

<details>
<summary><b>Glossary: new to machine learning? Start here.</b></summary>

<br>

| Term | Meaning |
|---|---|
| **Class imbalance** | One outcome (fraud) is much rarer than the other (legitimate). |
| **Risk score** | A number between 0 and 1 from the model; higher means more suspicious. |
| **Threshold** | The score above which a transaction is flagged for review. |
| **False negative (FN)** | A real fraud the model missed. A direct financial loss. |
| **False positive (FP)** | An honest transaction flagged by mistake (a false alarm). |
| **Precision** | Of all flagged transactions, the share that really were fraud. |
| **Recall** | Of all real frauds, the share we caught. |
| **PR-AUC** | One number summarising the precision/recall trade-off at every threshold. Our main metric. Random guessing scores about **0.035** here. |
| **Alert budget** | The share of transactions analysts can afford to review (e.g. 1%). |
| **Chronological split** | Train on the past, test on the future, like forecasting tomorrow's weather from earlier days only. |
| **Data leakage** | Accidentally using information the model would not have in real life, so results look better than they are. |
| **Calibration** | Adjusting scores so that 0.3 really means "about a 30% chance of fraud". |

</details>

## Data

| | |
|---|---|
| **Dataset** | [IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection) (Kaggle, Vesta Corporation, 2019) |
| **Size** | 590,540 real e-commerce transactions over 182 days |
| **Frauds** | 20,663 (3.50%, about 1 in 29) |
| **Target** | `isFraud` (1 = fraud, 0 = legitimate) |
| **Features** | Amount, product type, card and address codes, e-mail domains, device info, hundreds of anonymised columns (`C`, `D`, `M`, `V`, `id_`) |
| **Label source** | Reported chargebacks, spread to later transactions of the same user |

> [!WARNING]
> **The data are not included in this repository.** The Kaggle rules allow academic, non-commercial use but forbid redistribution. You must download the files yourself after accepting the [competition rules](https://www.kaggle.com/c/ieee-fraud-detection/rules).

## Method

```mermaid
flowchart LR
    A[Raw data<br/>590,540 transactions] --> B[Chronological split<br/>by day]
    B --> C[Preprocessing<br/>fitted on train only]
    C --> D[Models<br/>LogReg, Balanced RF<br/>XGBoost, CatBoost]
    D --> E[Select best model<br/>on validation]
    E --> F[Calibrate and<br/>choose thresholds<br/>on validation]
    F --> G[Evaluate ONCE<br/>on test]
    G --> H[Risk console]
```

**The split (strictly by time, never shuffled):**

| Set | Days | Transactions | Frauds | Fraud rate |
|---|---|---|---|---|
| **Train** | 1-119 | 410,601 | 14,419 | 3.51% |
| **Validation** | 120-151 | 90,613 | 3,130 | 3.45% |
| **Test** (used once) | 152-182 | 89,326 | 3,114 | 3.49% |

**Golden rules we followed**

1. Every data-dependent step (scaling, encoding, resampling) is fitted on the **training period only**.
2. Tuning used a chronological hold-out **inside** the training period. Validation was never used for tuning.
3. The test set was loaded **once**, after every choice was saved to disk.
4. Costs are explicit and **simulated**: a missed fraud costs its amount, and each alert costs USD 10.

## Main results

### Which model ranks transactions best?

PR-AUC (higher is better; random guessing is about 0.035):

```text
Logistic Regression  val   0.363  #######.............
Balanced RF          val   0.493  #########...........
CatBoost             val   0.549  ###########.........
XGBoost (final)      val   0.596  ############........
XGBoost (final)      TEST  0.538  ##########..........   95% CI 0.522-0.556
Logistic Regression  TEST  0.151  ###.................   collapsed on new data
```

| Model | Validation PR-AUC | Test PR-AUC |
|---|---|---|
| Logistic Regression (baseline) | 0.363 | 0.151 |
| Balanced Random Forest | 0.493 | not tested* |
| CatBoost | 0.549 | not tested* |
| **XGBoost (final)** | **0.596** | **0.538** |

<sub>*Only the selected model and the baseline were evaluated on test, as required by the protocol.</sub>

### Which threshold should we use?

Same XGBoost model, different thresholds, on the **untouched test period**:

| Policy | Share of transactions alerted | Precision | Recall | Simulated saving vs. no model |
|---|---|---|---|---|
| Budget 0.5% | 0.54% | 94% | 15% | USD 33,155 |
| **Budget 1% (operating point)** | 1.10% | 88% | 28% | USD 67,059 |
| Max F1 | 3.20% | 54% | 49% | USD 167,135 |
| Minimum cost | 10.23% | 24% | 72% | USD 249,527 |
| **Expected-cost rule (best)** | 9.16% | 22% | 58% | **USD 301,483** |

*Without any model, the simulated loss on the test period would be **USD 477,356**.*

### What we learned

- **No universal threshold exists.** It follows from review capacity or from error costs, and 0.5 has no business meaning.
- **Trees beat the linear baseline**, and they stayed stable on new data. The linear model extrapolated badly on unusual values.
- **Resampling, class weights and tuning did not improve ranking.** They mostly shift the score, which a good threshold can handle.
- **Threshold choice mattered at least as much as model choice.** Moving from the 1% budget to the cost-optimal threshold added USD 182,468 in simulated savings.
- **Thresholds age.** A fixed 1% threshold drifted between 0.9% and 1.4% alert share within one month.
- **Blind spots.** At the 1% budget, recall is about 0% for transactions above USD 1,000, which is why cost-based rules save much more.

<details>
<summary><b>How sensitive is the answer to the assumed review cost?</b></summary>

<br>

| Review cost per alert | Alert share at optimum | Precision | Recall |
|---|---|---|---|
| USD 2 | 32.0% | 9.9% | 92.0% |
| USD 5 | 16.7% | 17.6% | 84.7% |
| **USD 10** | **8.8%** | **29.6%** | **75.0%** |
| USD 20 | 6.0% | 39.4% | 68.1% |
| USD 50 | 3.0% | 62.0% | 53.9% |
| USD 100 | 1.6% | 83.1% | 38.5% |

The optimal operating point depends far more on the business assumption than on the choice between the two best models.

</details>

Full tables, figures and discussion: **[project report](reports/MLST_Project07_Fraud_Detection_Report.pdf)**.

## Transaction-risk console

Notebook 04 builds a single, offline HTML page where you can:

- move the **alert threshold** (as a share of transactions or as a score)
- change the simulated **review cost**
- watch alerts, precision, recall, the confusion matrix and the cost curve update live
- jump to the thresholds chosen on validation
- switch the ranking: final model, expected loss, or the baseline
- inspect an **alert queue** with the top three reasons behind each alert

<div align="center">

![Transaction-risk console](docs/risk_console.png)

**[Watch the demo video](#)** <!-- TODO: replace # with video link -->

</div>

> [!NOTE]
> The console embeds real transaction rows from the competition data, so it is **not published** here. Anyone with the Kaggle data can regenerate it by running notebook 04.

## Repository structure

```text
.
├── notebooks/
│   ├── 01_data_split_baseline.ipynb   # Data, EDA, label quality, split, baselines
│   ├── 02_models_comparison.ipynb     # Pipelines, imbalance strategies, tree models, tuning, SHAP
│   ├── 03_threshold_test.ipynb        # Calibration, threshold policies, final test, limitations
│   └── 04_risk_console.ipynb          # Builds the transaction-risk console
├── reports/                           # Full project report (DOCX and PDF)
├── results/                           # Result tables (CSV/JSON), figures, trained models
├── docs/                              # Screenshots
├── requirements.txt
├── LICENSE
└── README.md
```

## Quick start

The notebooks were developed in **Google Colab** (Python 3.13). A GPU is optional and speeds up XGBoost and CatBoost.

### 1. Get the data

1. Create a free [Kaggle](https://www.kaggle.com/) account and accept the [competition rules](https://www.kaggle.com/c/ieee-fraud-detection/rules).
2. Download `train_transaction.csv` and `train_identity.csv`.
3. Upload both files to Google Drive in a folder named **`MLST PROJEKT`**.

> **Shortcut:** add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab Secrets and notebook 01 downloads the files for you.

### 2. Run the notebooks in order

| # | Notebook | What it does | Open |
|---|---|---|---|
| 1 | Data and baselines | EDA, label checks, chronological split, baselines | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eavdic4-netizen/Financial-Transaction-Fraud-Detection-Under-Class-Imbalance/blob/main/notebooks/01_data_split_baseline.ipynb) |
| 2 | Model comparison | Trees, imbalance strategies, tuning, explanations | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eavdic4-netizen/Financial-Transaction-Fraud-Detection-Under-Class-Imbalance/blob/main/notebooks/02_models_comparison.ipynb) |
| 3 | Threshold and test | Calibration, threshold policies, final test | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eavdic4-netizen/Financial-Transaction-Fraud-Detection-Under-Class-Imbalance/blob/main/notebooks/03_threshold_test.ipynb) |
| 4 | Risk console | Builds the interactive demonstrator | [![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/eavdic4-netizen/Financial-Transaction-Fraud-Detection-Under-Class-Imbalance/blob/main/notebooks/04_risk_console.ipynb) |

Outputs (models, tables, figures, console) are written to `MLST PROJEKT/outputs/` in your Drive. A copy of the aggregate results is stored in [`results/`](results/).

### 3. Or run locally

```bash
git clone https://github.com/eavdic4-netizen/Financial-Transaction-Fraud-Detection-Under-Class-Imbalance.git
cd Financial-Transaction-Fraud-Detection-Under-Class-Imbalance
pip install -r requirements.txt
```

Place the two CSV files in a folder called `MLST data` in your home directory, then run the notebooks in order with Jupyter.

> [!TIP]
> - Keep `RUN_FINAL_TEST = False` in notebook 02. The test set is deliberately used **only** in notebook 03.
> - `FAST_MODE = True` (default) trains on all frauds plus 30% of legitimate rows (about 15 minutes). Set it to `False` to use every row.

## Reproducibility

- Fixed random seed (**42**) throughout
- Split saved once (`split_protocol.json` plus transaction IDs) and reloaded by every notebook, with assertions that the periods never overlap
- Notebook 03 checks that the reloaded model reproduces the saved validation scores (largest difference 9 x 10^-7)
- Tested with Python 3.13, scikit-learn 1.6.1, imbalanced-learn 0.14.2, XGBoost 3.4.1, CatBoost 1.2.10, pandas 2.2.3

## Limitations and ethics

<details>
<summary><b>Read before drawing conclusions</b></summary>

<br>

- **Simulation, not field validation.** Costs are assumptions (missed fraud = amount, review = USD 10). Real costs include chargeback fees, churn and partial recoveries.
- **Representativeness.** One e-commerce provider, about six months, anonymised features. Results may not transfer to other merchants, card-present payments or later periods. Performance dropped from validation to test.
- **Labels.** Reported chargebacks only, spread to related transactions. Unreported fraud looks legitimate, and recent fraud may be missing.
- **Fairness.** There are no protected attributes, but e-mail domain, device, address codes and product type can act as proxies. False-alarm rates differ between segments (for example mobile 1.0% vs. desktop 0.4%). A real system would need fairness monitoring, an appeal process and human review instead of automatic declines.
- **Privacy and licence.** The data are anonymised but describe real transactions. Raw data and the console are not redistributed.
- **Deployment.** Latency, retraining, drift detection and label delay were not studied. The final model was trained on a 30% subsample of legitimate transactions for speed.

</details>

## References

Main sources (all 16 are listed in the report):

1. Saito & Rehmsmeier (2015). *The Precision-Recall Plot Is More Informative than the ROC Plot...* PLoS ONE.
2. Le Borgne et al. (2022). *Reproducible Machine Learning for Credit Card Fraud Detection: Practical Handbook.* ULB.
3. Dal Pozzolo et al. (2018). *Credit Card Fraud Detection: A Realistic Modeling and a Novel Learning Strategy.* IEEE TNNLS.
4. Dal Pozzolo et al. (2015). *Calibrating Probability with Undersampling for Unbalanced Classification.* IEEE SSCI.
5. Elkan (2001). *The Foundations of Cost-Sensitive Learning.* IJCAI.
6. Chawla et al. (2002). *SMOTE: Synthetic Minority Over-sampling Technique.* JAIR.
7. Chen & Guestrin (2016). *XGBoost: A Scalable Tree Boosting System.* KDD.
8. Prokhorenkova et al. (2018). *CatBoost: Unbiased Boosting with Categorical Features.* NeurIPS.
9. Hayat & Magnier (2025). *Data Leakage and Deceptive Performance in Credit Card Fraud Detection.* arXiv:2506.02703.
10. Lundberg & Lee (2017). *A Unified Approach to Interpreting Model Predictions.* NeurIPS.

<details>
<summary><b>How to cite this project</b></summary>

<br>

```bibtex
@misc{fraud_threshold_mlst2026,
  title  = {Financial Transaction Fraud Detection Under Class Imbalance},
  author = {<Name 1> and <Name 2> and <Name 3> and <Name 4>},
  year   = {2026},
  note   = {MLST course project, Academic Year 2026/2027},
  url    = {https://github.com/eavdic4-netizen/Financial-Transaction-Fraud-Detection-Under-Class-Imbalance}
}
```

</details>

## Team
| Name | GitHub |
|---|---|
| Ena Avdić | [@eavdic4-netizen](https://github.com/eavdic4-netizen) |
| Lamija Turčalo | [@lturcalo1](https://github.com/lturcalo1) |
| Ajna Vegara | [@avegara1-spec](https://github.com/avegara1-spec) |



**Course:** Machine Learning: Supervised Techniques (MLST) 

## Licence

The **code** is released under the [MIT licence](LICENSE).
The **IEEE-CIS dataset** is *not* covered by this licence and remains subject to the [Kaggle competition rules](https://www.kaggle.com/c/ieee-fraud-detection/rules).
