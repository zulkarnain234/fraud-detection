import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def split_data(df: pd.DataFrame, test_size: float, val_size: float, random_state: int):
    X = df.drop(columns=["Class"])
    y = df["Class"].astype(int)

    # 1) Train+Val vs Test
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    # 2) Train vs Val (val_size is fraction of trainval)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=val_size, random_state=random_state, stratify=y_trainval
    )

    return X_train, X_val, X_test, y_train, y_val, y_test

def scale_time_amount(X_train, X_val, X_test):
    # Only scale Time + Amount; PCA components are already transformed
    cols = ["Time", "Amount"]
    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_val_scaled = X_val.copy()
    X_test_scaled = X_test.copy()

    scaler.fit(X_train_scaled[cols])
    for Xs in (X_train_scaled, X_val_scaled, X_test_scaled):
        Xs[cols] = scaler.transform(Xs[cols])

    return X_train_scaled, X_val_scaled, X_test_scaled, scaler
