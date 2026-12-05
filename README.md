# CSC172-Data Mining and Analysis
Multi-Class Network Intrusion Detection on UNSW-NB15: An Empirical Evaluation of Classical Classifiers Under Class Imbalance and Feature Redundancy

# Multi-Class Network Intrusion Detection on UNSW-NB15

Reproducible machine learning pipeline evaluating class-imbalance mitigation and feature ablation across 10 traffic categories (`Normal` + 9 attack types) on the UNSW-NB15 dataset.

## Repository Structure
- `data/README.md` — Instructions for placing `unsw_train.csv` and `unsw_test.csv` in `data/raw/`
- `src/` — Modular data loading, statistical relevance tests (`MI`, `Chi2`, `Kruskal-Wallis`, `VIF`), leakage-free preprocessing, `ImbPipeline` models, and evaluation utilities
- `notebooks/01_eda_unsw_nb15.ipynb` — Exploratory data analysis and distributional diagnostics
- `notebooks/02_modeling_and_ablation.ipynb` — 5-fold CV imbalance benchmark, feature ablation, and holdout test evaluation
- `results/tables/` & `results/figures/` — Exported CSV metrics and 300-DPI figures

## Setup
```bash
pip install -r requirements.txt
