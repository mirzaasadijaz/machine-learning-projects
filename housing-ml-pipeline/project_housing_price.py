"""California housing price pipeline: training, inference and evaluation in one script.

Usage:
    python project_housing_price.py            # train if no model exists, otherwise predict
    python project_housing_price.py train
    python project_housing_price.py predict
    python project_housing_price.py evaluate   # compare output.csv with input.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "dataset" / "archive" / "housing.csv"
INPUT_FILE = PROJECT_DIR / "input.csv"
OUTPUT_FILE = PROJECT_DIR / "output.csv"
MODEL_FILE = PROJECT_DIR / "model.pkl"
PIPELINE_FILE = PROJECT_DIR / "pipeline.pkl"

TARGET_COLUMN = "median_house_value"
CATEGORICAL_COLUMNS = ["ocean_proximity"]
NUMERIC_COLUMNS = [
    "longitude", "latitude", "housing_median_age", "total_rooms",
    "total_bedrooms", "population", "households", "median_income",
]  # fmt: skip
FEATURE_COLUMNS = NUMERIC_COLUMNS + CATEGORICAL_COLUMNS


def require_columns(df: pd.DataFrame, columns: list[str]) -> None:
    """Raise a clear error when a dataset does not have the expected columns."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def build_pipeline(num_attrib: list[str], cat_attrib: list[str]) -> ColumnTransformer:
    """Impute and scale numeric columns; one-hot encode categorical columns."""
    num_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    cat_pipeline = Pipeline([("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([
        ("num", num_pipeline, num_attrib),
        ("cat", cat_pipeline, cat_attrib),
    ])


def split_by_income(housing: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return an 80/20 train/test split, stratified by median-income band."""
    income_band = pd.cut(
        housing["median_income"],
        bins=[0.0, 1.5, 3.0, 4.5, 6.0, np.inf],
        labels=[1, 2, 3, 4, 5],
    )
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    train_index, test_index = next(splitter.split(housing, income_band))
    return housing.iloc[train_index], housing.iloc[test_index]


def train_model(
    train: pd.DataFrame, n_estimators: int = 100
) -> tuple[RandomForestRegressor, ColumnTransformer]:
    """Fit the preprocessing pipeline and the random forest on training rows only."""
    pipeline = build_pipeline(NUMERIC_COLUMNS, CATEGORICAL_COLUMNS)
    prepared = pipeline.fit_transform(train[FEATURE_COLUMNS])
    model = RandomForestRegressor(n_estimators=n_estimators, random_state=RANDOM_STATE)
    model.fit(prepared, train[TARGET_COLUMN])
    return model, pipeline


def predict(
    model: RandomForestRegressor, pipeline: ColumnTransformer, data: pd.DataFrame
) -> pd.DataFrame:
    """Return a copy of ``data`` with ``median_house_value`` set to the predictions."""
    require_columns(data, FEATURE_COLUMNS)
    predictions = model.predict(pipeline.transform(data[FEATURE_COLUMNS]))
    return data.assign(**{TARGET_COLUMN: predictions})


def regression_metrics(actual: pd.Series, predicted: pd.Series | np.ndarray) -> dict[str, float]:
    """RMSE and MAE in dollars, and R2."""
    return {
        "rmse": root_mean_squared_error(actual, predicted),
        "mae": mean_absolute_error(actual, predicted),
        "r2": r2_score(actual, predicted),
    }


def evaluate_predictions(actual: pd.DataFrame, predicted: pd.DataFrame) -> pd.DataFrame:
    """Compare predictions with true values, next to a constant (mean) baseline.

    The baseline uses the mean of the evaluated rows, so its R2 is 0 by definition.
    """
    for df in (actual, predicted):
        require_columns(df, [*FEATURE_COLUMNS, TARGET_COLUMN])
    if not actual[FEATURE_COLUMNS].equals(predicted[FEATURE_COLUMNS]):
        raise ValueError("The two files do not describe the same rows in the same order")
    truth = actual[TARGET_COLUMN]
    return pd.DataFrame({
        "Mean baseline": regression_metrics(truth, np.full(len(truth), truth.mean())),
        "Random forest": regression_metrics(truth, predicted[TARGET_COLUMN]),
    }).T


def run_training() -> None:
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"{DATA_FILE} not found. See README.md for the download steps.")
    housing = pd.read_csv(DATA_FILE)
    require_columns(housing, [*FEATURE_COLUMNS, TARGET_COLUMN])
    train, test = split_by_income(housing)
    test.to_csv(INPUT_FILE, index=False)
    model, pipeline = train_model(train)
    joblib.dump(model, MODEL_FILE)
    joblib.dump(pipeline, PIPELINE_FILE)
    print("Model is trained. Run the script again to predict on input.csv.")


def run_inference() -> None:
    for path in (MODEL_FILE, PIPELINE_FILE, INPUT_FILE):
        if not path.exists():
            raise FileNotFoundError(f"{path.name} not found. Run the train command first.")
    # joblib files can execute code when loaded: only load models you trust.
    model, pipeline = joblib.load(MODEL_FILE), joblib.load(PIPELINE_FILE)
    predict(model, pipeline, pd.read_csv(INPUT_FILE)).to_csv(OUTPUT_FILE, index=False)
    print(f"Inference is complete. Results saved in {OUTPUT_FILE.name}.")


def run_evaluation() -> None:
    for path in (INPUT_FILE, OUTPUT_FILE):
        if not path.exists():
            raise FileNotFoundError(f"{path.name} not found. Run train, then predict.")
    print(evaluate_predictions(pd.read_csv(INPUT_FILE), pd.read_csv(OUTPUT_FILE)).round(3))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Housing price pipeline (educational)")
    parser.add_argument(
        "command", nargs="?", choices=["auto", "train", "predict", "evaluate"], default="auto"
    )
    command = parser.parse_args(argv).command
    if command == "auto":
        command = "predict" if MODEL_FILE.exists() else "train"
    actions = {"train": run_training, "predict": run_inference, "evaluate": run_evaluation}
    try:
        actions[command]()
    except (FileNotFoundError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
