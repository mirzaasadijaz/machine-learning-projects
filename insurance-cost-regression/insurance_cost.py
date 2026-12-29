"""Medical insurance cost regression: pipeline, model comparison and a small CLI.

Educational project. The predictions are not insurance quotes.

Usage:
    python insurance_cost.py evaluate
    python insurance_cost.py train
    python insurance_cost.py predict people.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import RegressorMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "insurance.csv"
MODEL_FILE = PROJECT_DIR / "charge_model.pkl"

NOMINAL_COLUMNS = ["children", "region"]
NUMERIC_COLUMNS = ["age", "bmi"]
BINARY_COLUMNS = ["sex", "smoker"]
FEATURE_COLUMNS = ["age", "sex", "bmi", "children", "smoker", "region"]
TARGET_COLUMN = "charges"


def load_data(path: str | Path = DATA_FILE) -> pd.DataFrame:
    """Load the insurance dataset."""
    return pd.read_csv(path)


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the fixed 80/20 train/test split, stratified by region."""
    return train_test_split(
        df, test_size=0.2, stratify=df["region"], random_state=RANDOM_STATE
    )


def build_preprocessor() -> ColumnTransformer:
    """Impute, encode and scale. Unknown ``sex`` or ``smoker`` values raise an error."""
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    binary = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("encode", OrdinalEncoder(categories=[["female", "male"], ["no", "yes"]])),
    ])
    return ColumnTransformer([
        ("nom", nominal, NOMINAL_COLUMNS),
        ("num", numeric, NUMERIC_COLUMNS),
        ("bin", binary, BINARY_COLUMNS),
    ])


def build_model(regressor: RegressorMixin, log_target: bool = True) -> Pipeline | TransformedTargetRegressor:
    """Build preprocessing plus a regressor. Predictions are always in dollars."""
    pipeline = Pipeline([("preprocessor", build_preprocessor()), ("regressor", regressor)])
    if not log_target:
        return pipeline
    return TransformedTargetRegressor(pipeline, func=np.log1p, inverse_func=np.expm1)


def candidate_regressors() -> dict[str, RegressorMixin]:
    """The regressors compared in the project, plus a constant baseline."""
    return {
        "Mean baseline": DummyRegressor(),
        "Linear regression": LinearRegression(),
        "Decision tree": DecisionTreeRegressor(random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
        "SVR (RBF)": SVR(kernel="rbf", C=1000.0),
        "Random forest": RandomForestRegressor(n_estimators=300, random_state=RANDOM_STATE),
    }


def compare_models(train: pd.DataFrame) -> pd.DataFrame:
    """5-fold CV of every regressor with a raw and a log target, best mean R2 first.

    Scores are computed in dollars for both variants, so they are comparable.
    """
    cv = KFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for name, regressor in candidate_regressors().items():
        for log_target in (False, True):
            scores = cross_validate(
                build_model(regressor, log_target),
                train[FEATURE_COLUMNS],
                train[TARGET_COLUMN],
                cv=cv,
                scoring=["r2", "neg_mean_absolute_error"],
                n_jobs=-1,
            )
            rows.append({
                "model": name,
                "log_target": log_target,
                "r2_mean": scores["test_r2"].mean(),
                "r2_std": scores["test_r2"].std(),
                "mae_mean": -scores["test_neg_mean_absolute_error"].mean(),
            })
    return pd.DataFrame(rows).sort_values("r2_mean", ascending=False, ignore_index=True)


def fit_final_model(train: pd.DataFrame) -> TransformedTargetRegressor:
    """Fit the configuration that wins the comparison: random forest on a log target."""
    model = build_model(candidate_regressors()["Random forest"], log_target=True)
    return model.fit(train[FEATURE_COLUMNS], train[TARGET_COLUMN])


def regression_metrics(actual: pd.Series, predicted: np.ndarray) -> dict[str, float]:
    """R2, MAE and RMSE in dollars, and MAPE as a fraction."""
    return {
        "r2": r2_score(actual, predicted),
        "mae": mean_absolute_error(actual, predicted),
        "rmse": root_mean_squared_error(actual, predicted),
        "mape": mean_absolute_percentage_error(actual, predicted),
    }


def predict(model: TransformedTargetRegressor, people: pd.DataFrame) -> np.ndarray:
    """Predict yearly charges in dollars for rows with the original column values."""
    missing = [column for column in FEATURE_COLUMNS if column not in people.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    return model.predict(people[FEATURE_COLUMNS])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Insurance cost regression (educational)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("evaluate", help="cross-validate all candidate models")
    commands.add_parser("train", help="fit, test and save the final model")
    predict_parser = commands.add_parser("predict", help="score a CSV of people")
    predict_parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)

    if args.command == "predict":
        if not MODEL_FILE.exists():
            parser.error(f"{MODEL_FILE.name} not found; run the train command first")
        if not args.input.exists():
            parser.error(f"input file not found: {args.input}")
        people = pd.read_csv(args.input)
        # joblib files can execute code when loaded: only load models you trust.
        try:
            people["predicted_charges"] = predict(joblib.load(MODEL_FILE), people).round(2)
        except ValueError as error:
            parser.error(str(error))
        print(people.to_csv(index=False), end="")
        return

    train, test = split_data(load_data())
    if args.command == "evaluate":
        print(compare_models(train).round(3).to_string(index=False))
        return
    model = fit_final_model(train)
    metrics = regression_metrics(test[TARGET_COLUMN], predict(model, test))
    print("Test set:", ", ".join(f"{name}={value:,.3f}" for name, value in metrics.items()))
    joblib.dump(model, MODEL_FILE)
    print(f"Saved {MODEL_FILE.name}")


if __name__ == "__main__":
    main()
