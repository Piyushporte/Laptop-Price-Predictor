from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT_DIR / "models"
DATA_DIR = ROOT_DIR / "data"


def _load_joblib(path: Path, artifact_name: str) -> Any:
    if not path.exists():
        raise FileNotFoundError(
            f"{artifact_name} was not found at {path}. "
            "Run `python train_model.py` from the project directory first."
        )
    return joblib.load(path)


def load_model(model_path: Path | None = None) -> Any:
    """Load the trained regression model."""
    return _load_joblib(model_path or MODELS_DIR / "laptop_model.pkl", "Trained model")


def load_preprocessor(preprocessor_path: Path | None = None) -> Any:
    """Load the fitted ColumnTransformer preprocessor."""
    return _load_joblib(preprocessor_path or MODELS_DIR / "preprocessor.pkl", "Preprocessor")


def load_column_names(columns_path: Path | None = None) -> list[str]:
    """Load model input column names used before preprocessing."""
    return _load_joblib(columns_path or MODELS_DIR / "columns.pkl", "Column names")


def load_feature_names(feature_names_path: Path | None = None) -> list[str]:
    """Load transformed feature names produced by the preprocessor."""
    return _load_joblib(feature_names_path or MODELS_DIR / "feature_names.pkl", "Feature names")


def load_metrics(metrics_path: Path | None = None) -> dict[str, Any]:
    """Load saved model performance metrics."""
    path = metrics_path or MODELS_DIR / "metrics.json"
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def load_dataset(prefer_cleaned: bool = True) -> pd.DataFrame:
    """Load cleaned data if available, otherwise load the raw CSV."""
    cleaned_path = DATA_DIR / "cleaned_laptops.csv"
    raw_path = DATA_DIR / "raw_laptops.csv"
    path = cleaned_path if prefer_cleaned and cleaned_path.exists() else raw_path
    if not path.exists():
        raise FileNotFoundError(
            f"No dataset found in {DATA_DIR}. Download the Kaggle CSV and save it as "
            "`data/raw_laptops.csv`, then run `python train_model.py`."
        )
    return pd.read_csv(path)
