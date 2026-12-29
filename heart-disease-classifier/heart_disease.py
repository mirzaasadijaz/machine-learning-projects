"""Heart disease classifier: data loading, pipeline, evaluation and a small CLI.

Educational project. Not a medical device and not suitable for diagnosis.

Usage:
    python heart_disease.py train
    python heart_disease.py evaluate
    python heart_disease.py predict patients.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd
from sklearn.base import ClassifierMixin
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    RepeatedStratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 42
PROJECT_DIR = Path(__file__).resolve().parent
DATA_FILE = PROJECT_DIR / "processed.cleveland.data"
MODEL_FILE = PROJECT_DIR / "heart_model.pkl"

NOMINAL_COLUMNS = ["cp", "restecg", "slope", "thal"]
NUMERIC_COLUMNS = ["age", "trestbps", "chol", "thalach", "oldpeak", "ca"]
BINARY_COLUMNS = ["sex", "fbs", "exang"]
FEATURE_COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal",
]  # fmt: skip
TARGET_COLUMN = "target"


def load_data(path: str | Path = DATA_FILE) -> pd.DataFrame:
    """Load the headerless UCI file; ``?`` becomes NaN and the target becomes 0/1."""
    df = pd.read_csv(path, names=[*FEATURE_COLUMNS, TARGET_COLUMN], na_values="?")
    df[TARGET_COLUMN] = (df[TARGET_COLUMN] > 0).astype(int)
    return df


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Return the fixed, stratified 80/20 split: X_train, X_test, y_train, y_test."""
    return train_test_split(
        df[FEATURE_COLUMNS],
        df[TARGET_COLUMN],
        test_size=0.2,
        stratify=df[TARGET_COLUMN],
        random_state=RANDOM_STATE,
    )


def build_preprocessor() -> ColumnTransformer:
    """Impute, encode and scale. Fitted inside the pipeline, so only on training folds."""
    nominal = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    return ColumnTransformer([
        ("nom", nominal, NOMINAL_COLUMNS),
        ("num", numeric, NUMERIC_COLUMNS),
        ("bin", SimpleImputer(strategy="most_frequent"), BINARY_COLUMNS),
    ])


def build_model(classifier: ClassifierMixin | None = None) -> Pipeline:
    """Build preprocessing plus a classifier (default: RBF SVM with calibrated probabilities)."""
    if classifier is None:
        # Replaces SVC(probability=True), which scikit-learn deprecated in 1.9.
        classifier = CalibratedClassifierCV(SVC(kernel="rbf"), ensemble=False)
    return Pipeline([("preprocess", build_preprocessor()), ("model", classifier)])


def candidate_models() -> dict[str, Pipeline]:
    """The SVM and the two baselines it is compared with."""
    return {
        "Majority class": build_model(DummyClassifier(strategy="most_frequent")),
        "Logistic regression": build_model(LogisticRegression(max_iter=1000)),
        "SVM (RBF)": build_model(),
    }


def cross_validate_models(X: pd.DataFrame, y: pd.Series, n_repeats: int = 10) -> pd.DataFrame:
    """Repeated stratified 5-fold CV; returns the mean and std of each metric per model."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=n_repeats, random_state=RANDOM_STATE)
    metrics = ["accuracy", "recall", "roc_auc"]
    rows = {}
    for name, model in candidate_models().items():
        scores = cross_validate(model, X, y, cv=cv, scoring=metrics)
        rows[name] = {
            f"{metric}_{stat}": getattr(scores[f"test_{metric}"], stat)()
            for metric in metrics
            for stat in ("mean", "std")
        }
    return pd.DataFrame(rows).T


def predict(model: Pipeline, patients: pd.DataFrame) -> pd.DataFrame:
    """Return the predicted class and disease probability for each patient row."""
    missing = [column for column in FEATURE_COLUMNS if column not in patients.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    features = patients[FEATURE_COLUMNS].apply(pd.to_numeric)
    return pd.DataFrame(
        {
            "prediction": model.predict(features),
            "disease_probability": model.predict_proba(features)[:, 1],
        },
        index=patients.index,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Heart disease classifier (educational)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("train", help="fit on the training split and save the model")
    commands.add_parser("evaluate", help="cross-validate the SVM against its baselines")
    predict_parser = commands.add_parser("predict", help="score a CSV of patients")
    predict_parser.add_argument("input", type=Path)
    args = parser.parse_args(argv)

    if args.command == "predict":
        if not MODEL_FILE.exists():
            parser.error(f"{MODEL_FILE.name} not found; run the train command first")
        if not args.input.exists():
            parser.error(f"input file not found: {args.input}")
        # joblib files can execute code when loaded: only load models you trust.
        try:
            result = predict(joblib.load(MODEL_FILE), pd.read_csv(args.input))
        except ValueError as error:
            parser.error(str(error))
        print(result.to_csv(index=False), end="")
        return

    X_train, X_test, y_train, y_test = split_data(load_data())
    if args.command == "evaluate":
        print(cross_validate_models(X_train, y_train).round(3).to_string())
        return
    model = build_model().fit(X_train, y_train)
    joblib.dump(model, MODEL_FILE)
    print(f"Test accuracy: {model.score(X_test, y_test):.3f} on {len(y_test)} patients")
    print(f"Saved {MODEL_FILE.name}")


if __name__ == "__main__":
    main()
