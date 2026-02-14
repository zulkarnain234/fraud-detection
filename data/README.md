# Data Instructions

This repository expects the dataset at:

`data/raw/creditcard.csv`

> If you are publishing this repo publicly, **do not commit the raw CSV**.
The `.gitignore` is already configured to ignore it.

Dataset columns:
- `V1` ... `V28` (PCA components)
- `Time` (seconds elapsed since first transaction)
- `Amount` (transaction amount)
- `Class` (0 = non-fraud, 1 = fraud)
