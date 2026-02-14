# Methodology

1. Load data
2. Train/validation/test split using stratification
3. Preprocess:
   - Standardize `Time` and `Amount`
   - Leave PCA components as-is (already scaled by PCA)
4. Baseline model:
   - Logistic Regression with `class_weight='balanced'`
5. Optional imbalance handling:
   - SMOTE (via imbalanced-learn) in training only
6. Evaluate with AUPRC and PR curve
7. Save model + metrics + plot outputs
