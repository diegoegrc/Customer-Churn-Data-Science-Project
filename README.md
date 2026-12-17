# Customer Churn Prediction

**Author:** Diego Garcia  
**Domain:** Telecommunications · Customer retention · Supervised classification

## Overview

This independent portfolio project develops a classification model to identify telecom customers at risk of churn and support targeted retention outreach. The workflow covers data quality assessment, group-aware validation, exploratory data analysis, model-specific preprocessing, feature-set and class-weight comparisons, hyperparameter optimization, and classification threshold selection.

The dataset contains 3,150 anonymized observations. Because identical predictor profiles and conflicting outcomes are present, repeated full-profile groups are kept together during splitting and cross-validation. The modeling objective prioritizes recall while still considering precision; F2-score is the primary selection metric.

## Results

**Selected model:** Histogram-based Gradient Boosting, using all 11 retained predictors, balanced class weights, 31 maximum leaf nodes, L2 regularization of 5, and classification threshold 0.43.

| Metric | Held-out test result |
|---|---:|
| Accuracy | 94.98% |
| Precision (churn) | 77.86% |
| Recall (churn) | 96.23% |
| F1-score (churn) | 0.8608 |
| **F2-score (churn)** | **0.9189** |
| Average precision | 0.9423 |

The held-out test set contains 657 observations, including 106 actual churn cases.

| Actual / Predicted | Retained | Churned |
|---|---:|---:|
| Retained | 522 | 29 |
| Churned | 4 | 102 |

The model identified 102 of 106 churn cases, flagged 131 observations for potential outreach, and produced 29 false-positive alerts. In this sample, a retention team could focus on about 20% of customers while identifying over 96% of actual churners. These are screening results, not measured retention success or financial savings.

## Methodology

- **Data quality:** Resolved spacing inconsistencies in column names, examined 300 repeated rows and 14 conflicting predictor profiles, retained uncertain duplicates, and excluded redundant Age and undocumented Customer Value.
- **Validation:** Defined 2,836 groups from identical retained predictors; reserved a group-disjoint holdout of 657 observations and evaluated models using five-fold group-aware cross-validation on 2,493 training observations.
- **EDA:** Used Pearson correlation, mutual information, count plots, conditional churn rates, histograms, and box plots.
- **Model comparison:** Evaluated Logistic Regression, Random Forest, and Histogram-based Gradient Boosting using full/reduced feature sets and unweighted/balanced class weights (12 configurations).
- **Optimization:** Tuned maximum leaf nodes and L2 regularization, then assessed 99 decision thresholds from out-of-fold predictions. Chose threshold 0.43 according to the recall-focused F2 objective.

The selected configuration achieved mean cross-validation F2 of 0.9003 after tuning and pooled out-of-fold F2 of 0.8998 at threshold 0.43. Final performance is measured separately on the held-out test set.

## Project files and how to run

- [customer_churn_portfolio.ipynb](customer_churn_portfolio.ipynb): Complete analysis, annotated code, visualizations, recorded outputs, and interpretation.
- [README.md](README.md): Project summary and reproducibility instructions.

Use a Python environment with Jupyter and compatible versions of the required packages. For example:

```bash
python -m pip install jupyterlab pandas numpy scipy matplotlib "seaborn>=0.12" "scikit-learn>=1.2"
jupyter lab
```

Open the notebook and run all cells from a fresh kernel. Internet access is required because the original data is loaded from the official UCI download. Cross-validation and grid search may take several minutes. Exact original dependency versions were not recorded; the uploaded notebook metadata reports Python 3.13.9. Recorded outputs are included for review and may vary when rerun with different software versions.

## Limitations and future work

- The data come from a single historical telecom company, with no usable customer identifier or row-level timestamps. Validate on newer, independent customer cohorts before deployment.
- Profile grouping reduces exact-profile overlap, but cannot establish customer identity. The reduced feature set may create additional identical patterns across original groups.
- Feature documentation is incomplete, including the observed Charge Amount code outside the documented range. Confirm feature definitions and availability at the intended prediction cutoff.
- The minority class has relatively few examples; model and threshold selection used the same training folds. Use independent or nested validation to better quantify uncertainty.
- Prediction scores are not calibrated probabilities. Actual retention costs, customer lifetime values and intervention effectiveness are not available; no realized savings are claimed.
- Examine subgroup performance and fairness, and validate the impact of targeted retention interventions using a controlled pilot.

## Dataset attribution

Iranian Churn. (2020). UCI Machine Learning Repository. [DOI: 10.24432/C5JW3Z](https://doi.org/10.24432/C5JW3Z). [Dataset and documentation](https://archive.ics.uci.edu/dataset/563/iranian+churn+dataset). Licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The source data were obtained from UCI; column-label standardization and model development were performed as part of this project. Generative AI was used as a learning, debugging, and documentation assistant.
