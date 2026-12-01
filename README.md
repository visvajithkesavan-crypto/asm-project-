# MATH F432 Applied Statistical Methods: Individual Assignment

**Visvajith Kesavan** (2024A7PS0158U), BITS Pilani, Dubai Campus. First Semester 2026-27.

This repository holds the code, data and outputs for the two topics in the assignment report.

| | Topic | Question | Dataset |
|---|---|---|---|
| 1 | Categorical independent variables and logistic regression (Module 8) | Which demographic, credit-limit and repayment-behaviour factors predict whether a credit-card client defaults next month, and how well does the model identify defaulters it has not seen? | UCI *Default of Credit Card Clients*: 30,000 clients, 6,636 defaults |
| 2 | Hotelling's T², Mahalanobis D² and discriminant analysis (Module 9) | Do bankrupt and solvent firms differ on a multivariate profile of financial ratios, and how accurately can a linear discriminant function classify them? | UCI *Taiwanese Bankruptcy Prediction*: 6,819 firms, 220 bankrupt |

## Repository layout

```
topic8_logistic.py        Topic 1: logistic regression (report Outputs 1.1-1.12, Figures 1.1-1.4)
topic9_discriminant.py    Topic 2: Hotelling's T², D², MANOVA, LDA/QDA (Outputs 2.1-2.13, Figures 2.1-2.3)
data/
  credit_default.xls      UCI dataset 350 (original file: "default of credit card clients.xls")
  taiwan_bankruptcy.csv   UCI dataset 572 (original file: "data.csv")
out/                      Every output table (.txt) and figure (.png) used in the report
requirements.txt
```

## How to run

```bash
pip install -r requirements.txt
python topic8_logistic.py
python topic9_discriminant.py
```

Each script reads its dataset from `data/` and writes its tables and figures to `out/`, replacing the copies already there. You can also pass a different path to a data file as the first argument, for example `python topic8_logistic.py "default of credit card clients.xls"`.

All random steps use seed 42, so the results reproduce exactly. The scripts were tested on Python 3.11 (with packages from 2023-24) and Python 3.13 (with the latest packages), and both produced identical outputs. On recent pandas versions, Topic 1 prints a harmless deprecation warning about the `xlrd` Excel reader.

## Where each report output comes from

| Report | File in `out/` |
|---|---|
| Outputs 1.1-1.3 | `t8_01_data.txt`, `t8_02_chisq.txt`, `t8_03_split.txt` |
| Output 1.4 (nested models) | `t8_05_nested.txt` |
| Output 1.5 (final model) | `t8_04_model3_summary.txt` |
| Outputs 1.6-1.10 | `t8_06_block_lr.txt` to `t8_10_influence.txt` |
| Output 1.11 (Hosmer-Lemeshow) | `t8_12_hosmer.txt` |
| Output 1.12 (ROC and confusion matrices) | `t8_13_roc_cm.txt` |
| Figures 1.1-1.4 | `t8_forest.png`, `t8_logit_lin.png`, `t8_calibration.png`, `t8_roc.png` |
| Outputs 2.1-2.13 | `t9_01_sample.txt` to `t9_13_robust.txt` (same order) |
| Figures 2.1-2.3 | `t9_boxplots.png`, `t9_qq.png`, `t9_scores.png` |

## Data sources

Both datasets come from the UCI Machine Learning Repository and are shared under the [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) licence. They are included here unchanged apart from the file names.

- I.-C. Yeh, "Default of credit card clients," UCI Machine Learning Repository, 2016. https://archive.ics.uci.edu/dataset/350
- "Taiwanese bankruptcy prediction," UCI Machine Learning Repository, 2020. https://archive.ics.uci.edu/dataset/572, doi: 10.24432/C5004D
