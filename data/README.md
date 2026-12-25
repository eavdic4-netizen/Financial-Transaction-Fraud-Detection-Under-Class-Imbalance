# Data

This project uses the **IEEE-CIS Fraud Detection** dataset (Vesta Corporation, Kaggle, 2019).

The raw files are not included in this repository because of their size and the Kaggle competition rules. They can be downloaded from the [competition page](https://www.kaggle.com/c/ieee-fraud-detection/data).

## Files used

| File | Content |
|---|---|
| `train_transaction.csv` | Transaction records and the target label `isFraud` |
| `train_identity.csv` | Device and identity information, joined on `TransactionID` |

The Kaggle test files are not used because they have no labels.

## Chronological split

| Set | Days | Transactions | Fraud rate |
|---|---|---|---|
| Train | 1–119 | 410,601 | 3.51% |
| Validation | 120–151 | 90,613 | 3.45% |
| Test | 152–182 | 89,326 | 3.49% |

The split is created in Notebook 01, and the saved transaction IDs are reused in all later notebooks.
