import os
import json
import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from imblearn.over_sampling import SMOTE

from src.config import Paths, TrainingConfig
from src.data_load import load_raw
from src.preprocess import split_data, scale_time_amount

def main():
    paths = Paths()
    cfg = TrainingConfig()

    df = load_raw(paths.raw_csv)

    X_train, X_val, X_test, y_train, y_val, y_test = split_data(
        df, test_size=cfg.test_size, val_size=cfg.val_size, random_state=cfg.random_state
    )

    X_train, X_val, X_test, scaler = scale_time_amount(X_train, X_val, X_test)

    # Optional SMOTE (ONLY on training data)
    if cfg.use_smote:
        sm = SMOTE(random_state=cfg.random_state)
        X_train, y_train = sm.fit_resample(X_train, y_train)

    model = LogisticRegression(
        max_iter=2000,
        class_weight="balanced" if not cfg.use_smote else None,
        n_jobs=None,
        solver="lbfgs"
    )
    model.fit(X_train, y_train)

    # Validate
    val_scores = model.predict_proba(X_val)[:, 1]
    val_auprc = float(average_precision_score(y_val, val_scores))

    os.makedirs(paths.model_dir, exist_ok=True)
    os.makedirs(paths.report_dir, exist_ok=True)

    model_path = os.path.join(paths.model_dir, f"{cfg.model_name}.joblib")
    scaler_path = os.path.join(paths.model_dir, "scaler.joblib")
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)

    with open(os.path.join(paths.report_dir, "train_summary.json"), "w") as f:
        json.dump({
            "model": cfg.model_name,
            "use_smote": cfg.use_smote,
            "val_auprc": val_auprc,
            "random_state": cfg.random_state
        }, f, indent=2)

    print(f"Saved model: {model_path}")
    print(f"Validation AUPRC: {val_auprc:.6f}")

if __name__ == "__main__":
    main()
