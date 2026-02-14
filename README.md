# Credit Card Fraud Detection (AUPRC Focus)

This project analyzes the **European credit card transactions (Sept 2013)** dataset and builds a baseline machine learning pipeline to detect fraud in a **highly imbalanced** setting (fraud ≈ 0.172%).

## Dataset
- Transactions: 284,807  
- Fraud cases: 492  
- Features: `V1`–`V28` (PCA components), plus `Time` and `Amount`  
- Target: `Class` (1 = Fraud, 0 = Non-fraud)

> This repo expects the dataset at: `data/raw/creditcard.csv`  
> For a public GitHub repo, **do not commit the CSV** (already ignored in `.gitignore`).

## Why AUPRC (PR-AUC)?
Accuracy is misleading for extreme class imbalance. This project uses:
- **AUPRC (Average Precision)**
- Precision / Recall / F1
- Confusion Matrix
- Precision-Recall Curve

See: `docs/metrics.md`.

## Quickstart

### 1) Create environment
```bash
pip install -r requirements.txt
```

### 2) Run training
```bash
python -m src.train
```

### 3) Evaluate on test set
```bash
python -m src.evaluate
```

Outputs:
- `models/logreg_balanced.joblib`
- `models/scaler.joblib`
- `reports/train_summary.json`
- `reports/test_results.json`
- `reports/figures/pr_curve.png`

## Repo Structure
- `src/` reusable pipeline code (load → preprocess → train → evaluate)
- `docs/` methodology + metrics notes
- `reports/` metrics + figures
- `data/` (raw CSV ignored in git)

## Author
Zulkarnain [Last Name]
