from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV
from xgboost import XGBRegressor

from data_preprocessing import FEATURE_COLUMNS, MODELS_DIR, RANDOM_STATE, run_preprocessing


sns.set_theme(style="whitegrid")


def _rmse(y_true: pd.Series, y_pred: np.ndarray) -> float:
    return float(mean_squared_error(y_true, y_pred, squared=False))


def evaluate_model(model: Any, X_test: np.ndarray, y_test: pd.Series) -> dict[str, float]:
    predictions = model.predict(X_test)
    return {
        "rmse": _rmse(y_test, predictions),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "r2": float(r2_score(y_test, predictions)),
    }


def get_search_spaces() -> dict[str, tuple[Any, dict[str, list[Any]] | None]]:
    return {
        "Random Forest": (
            RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1),
            {
                "n_estimators": [30, 50, 80, 100],
                "max_depth": [6, 10, 14, None],
                "min_samples_split": [2, 6, 10],
                "min_samples_leaf": [1, 2, 4],
                "max_features": ["sqrt", 0.7, 1.0],
            },
        ),
        "Gradient Boosting": (
            GradientBoostingRegressor(random_state=RANDOM_STATE),
            {
                "n_estimators": [40, 60, 80, 100],
                "learning_rate": [0.03, 0.05, 0.08, 0.1],
                "max_depth": [2, 3, 4],
                "min_samples_split": [2, 6, 10],
                "subsample": [0.75, 0.9, 1.0],
            },
        ),
        "XGBoost": (
            XGBRegressor(
                objective="reg:squarederror",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                eval_metric="rmse",
            ),
            {
                "n_estimators": [40, 60, 80, 100],
                "learning_rate": [0.03, 0.05, 0.08, 0.1],
                "max_depth": [2, 3, 4],
                "subsample": [0.75, 0.9, 1.0],
                "colsample_bytree": [0.75, 0.9, 1.0],
                "reg_lambda": [0.75, 1.0, 1.5],
            },
        ),
        "Linear Regression": (LinearRegression(), None),
    }


def sample_for_search(X_train: np.ndarray, y_train: pd.Series, max_rows: int = 700) -> tuple[np.ndarray, pd.Series]:
    if len(y_train) <= max_rows:
        return X_train, y_train
    rng = np.random.default_rng(RANDOM_STATE)
    positions = np.sort(rng.choice(len(y_train), size=max_rows, replace=False))
    sampled_y = y_train.iloc[positions]
    sampled_X = X_train[positions]
    return sampled_X, sampled_y


def fit_models(X_train: np.ndarray, y_train: pd.Series, X_test: np.ndarray, y_test: pd.Series) -> tuple[str, Any, dict[str, Any]]:
    models = get_search_spaces()
    results: dict[str, Any] = {}
    best_name = ""
    best_model: Any = None
    best_r2 = -np.inf
    cv_folds = 3
    X_search, y_search = sample_for_search(X_train, y_train)
    if len(y_search) < len(y_train):
        print(f"Using {len(y_search):,} sampled rows for 50-iteration hyperparameter searches, then refitting on all {len(y_train):,} training rows.")

    for name, (estimator, params) in models.items():
        print(f"\nTraining {name}...")
        if params:
            search = RandomizedSearchCV(
                estimator=estimator,
                param_distributions=params,
                n_iter=50,
                cv=cv_folds,
                scoring="r2",
                random_state=RANDOM_STATE,
                n_jobs=-1,
                verbose=0,
            )
            search.fit(X_search, y_search)
            model = search.best_estimator_
            model.fit(X_train, y_train)
            best_params = search.best_params_
        else:
            model = estimator.fit(X_train, y_train)
            best_params = {}

        metrics = evaluate_model(model, X_test, y_test)
        results[name] = {"metrics": metrics, "best_params": best_params}
        print(f"{name} RMSE: Rs.{metrics['rmse']:,.0f}")
        print(f"{name} MAE: Rs.{metrics['mae']:,.0f}")
        print(f"{name} R2: {metrics['r2']:.4f}")

        if metrics["r2"] > best_r2:
            best_r2 = metrics["r2"]
            best_name = name
            best_model = model

    return best_name, best_model, results


def feature_importance_frame(model: Any, feature_names: list[str]) -> pd.DataFrame:
    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        importances = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        importances = np.zeros(len(feature_names))

    return (
        pd.DataFrame({"feature": feature_names, "importance": importances})
        .sort_values("importance", ascending=False)
        .head(10)
        .reset_index(drop=True)
    )


def save_feature_importance_plot(importances: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(11, 6))
    sns.barplot(data=importances, x="importance", y="feature", color="#2563eb")
    plt.title("Top 10 Feature Importances")
    plt.xlabel("Importance")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def save_actual_vs_predicted_plot(y_test: pd.Series, predictions: np.ndarray, output_path: Path) -> None:
    plt.figure(figsize=(7, 7))
    sns.scatterplot(x=y_test, y=predictions, color="#0f766e", s=55)
    min_value = min(float(y_test.min()), float(np.min(predictions)))
    max_value = max(float(y_test.max()), float(np.max(predictions)))
    plt.plot([min_value, max_value], [min_value, max_value], color="#dc2626", linestyle="--")
    plt.title("Actual vs Predicted Laptop Prices")
    plt.xlabel("Actual Price (INR)")
    plt.ylabel("Predicted Price (INR)")
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    preprocessing = run_preprocessing()
    X_train_processed = preprocessing.preprocessor.transform(preprocessing.X_train)
    X_test_processed = preprocessing.preprocessor.transform(preprocessing.X_test)
    feature_names = preprocessing.preprocessor.get_feature_names_out().tolist()

    best_name, best_model, results = fit_models(
        X_train_processed,
        preprocessing.y_train,
        X_test_processed,
        preprocessing.y_test,
    )
    predictions = best_model.predict(X_test_processed)
    importances = feature_importance_frame(best_model, feature_names)

    joblib.dump(best_model, MODELS_DIR / "laptop_model.pkl")
    joblib.dump(preprocessing.preprocessor, MODELS_DIR / "preprocessor.pkl")
    joblib.dump(FEATURE_COLUMNS, MODELS_DIR / "columns.pkl")
    joblib.dump(feature_names, MODELS_DIR / "feature_names.pkl")
    importances.to_csv(MODELS_DIR / "feature_importances.csv", index=False)
    save_feature_importance_plot(importances, MODELS_DIR / "feature_importance.png")
    save_actual_vs_predicted_plot(preprocessing.y_test, predictions, MODELS_DIR / "actual_vs_predicted.png")

    metrics_payload = {
        "best_model": best_name,
        "models": results,
        "test_size": int(len(preprocessing.y_test)),
        "train_size": int(len(preprocessing.y_train)),
    }
    with (MODELS_DIR / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics_payload, file, indent=2)

    print("\nModel training complete")
    print(f"Best model: {best_name}")
    print(f"Saved model to: {MODELS_DIR / 'laptop_model.pkl'}")
    print("\nTop 10 feature importances")
    print(importances.to_string(index=False))


if __name__ == "__main__":
    main()
