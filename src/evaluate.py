import os
import json
import joblib
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    classification_report
)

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

    model_path = os.path.join(paths.model_dir, f"{cfg.model_name}.joblib")
    scaler_path = os.path.join(paths.model_dir, "scaler.joblib")
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("Model/scaler not found. Run: python -m src.train")

    model = joblib.load(model_path)

    test_scores = model.predict_proba(X_test)[:, 1]
    auprc = float(average_precision_score(y_test, test_scores))

    precision, recall, thresholds = precision_recall_curve(y_test, test_scores)

    # Default threshold 0.5 (you can tune later)
    y_pred = (test_scores >= 0.5).astype(int)
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(y_test, y_pred, output_dict=True)

    os.makedirs(paths.fig_dir, exist_ok=True)
    os.makedirs(paths.report_dir, exist_ok=True)

    # Plot PR curve
    plt.figure()
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall Curve (AUPRC={auprc:.4f})")
    fig_path = os.path.join(paths.fig_dir, "pr_curve.png")
    plt.savefig(fig_path, dpi=200, bbox_inches="tight")
    plt.close()

    results = {
        "model": cfg.model_name,
        "test_auprc": auprc,
        "confusion_matrix_threshold_0.5": cm,
        "classification_report_threshold_0.5": report,
        "note": "For imbalanced data, prefer PR-AUC/AUPRC and tune threshold for business needs."
    }

    with open(os.path.join(paths.report_dir, "test_results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"Test AUPRC: {auprc:.6f}")
    print(f"Saved PR curve: {fig_path}")
    print(f"Saved results: {os.path.join(paths.report_dir, 'test_results.json')}")

if __name__ == "__main__":
    main()
