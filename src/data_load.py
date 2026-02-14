import pandas as pd

def load_raw(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    required = {"Time", "Amount", "Class"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return df
