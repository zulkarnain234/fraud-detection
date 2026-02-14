from dataclasses import dataclass

@dataclass(frozen=True)
class Paths:
    raw_csv: str = "data/raw/creditcard.csv"
    model_dir: str = "models"
    report_dir: str = "reports"
    fig_dir: str = "reports/figures"

@dataclass(frozen=True)
class TrainingConfig:
    test_size: float = 0.2
    val_size: float = 0.2  # fraction of remaining after test split
    random_state: int = 42
    use_smote: bool = True
    model_name: str = "logreg_smote"
