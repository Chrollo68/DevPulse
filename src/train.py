"""Train an explicitly requested demonstration classifier."""

import argparse
from pathlib import Path

import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.data_loader import SOURCE_COLUMN, TARGET_COLUMN
from src.preprocessing import split_by_provenance


MIN_TRAINING_ROWS = 30


def build_pipeline(features):
    """Build a categorical/numeric preprocessing and classification pipeline."""
    categorical = features.select_dtypes(include=["object", "string"]).columns.tolist()
    numeric = features.columns.difference(categorical).tolist()
    transformers = []
    if categorical:
        transformers.append(
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="most_frequent")),
                        ("encode", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    if numeric:
        transformers.append(
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("impute", SimpleImputer(strategy="median")),
                        ("scale", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    return Pipeline(
        steps=[
            ("preprocess", ColumnTransformer(transformers=transformers)),
            ("classifier", LogisticRegression(max_iter=2000)),
        ]
    )


def train_model(responses, model_path, include_synthetic_demo=False):
    """Train and save a model; synthetic data requires explicit opt-in."""
    if include_synthetic_demo:
        training_data = responses
        training_scope = "synthetic demonstration dataset"
    else:
        training_data, _ = split_by_provenance(responses)
        training_scope = "genuine responses"

    if len(training_data) < MIN_TRAINING_ROWS:
        raise ValueError(
            "Training stopped: {} has {} rows; at least {} are required for "
            "this workflow. The workbook contains only 11 genuine responses. "
            "Synthetic records are excluded by default; pass "
            "--include-synthetic-demo only for a demonstration, not for "
            "real-world conclusions.".format(
                training_scope, len(training_data), MIN_TRAINING_ROWS
            )
        )

    excluded = [TARGET_COLUMN, SOURCE_COLUMN, "Timestamp"]
    missing = [column for column in excluded[:2] if column not in training_data]
    if missing:
        raise ValueError("Required training columns are missing: {}".format(missing))

    features = training_data.drop(columns=excluded, errors="ignore")
    target = training_data[TARGET_COLUMN]
    model = build_pipeline(features)
    model.fit(features, target)

    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": features.columns.tolist(),
            "target_column": TARGET_COLUMN,
            "training_scope": training_scope,
        },
        model_path,
    )
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/processed/all_responses.csv",
        help="Path to the exported main-sheet CSV.",
    )
    parser.add_argument(
        "--model",
        default="models/productivity_classifier.joblib",
        help="Output path for the trained model.",
    )
    parser.add_argument(
        "--include-synthetic-demo",
        action="store_true",
        help=(
            "Explicitly allow synthetic rows for pipeline demonstration only; "
            "their metrics are not real-world evidence."
        ),
    )
    args = parser.parse_args()

    import pandas as pd

    responses = pd.read_csv(args.data)
    train_model(
        responses,
        args.model,
        include_synthetic_demo=args.include_synthetic_demo,
    )
    print("Saved demonstration model to {}.".format(args.model))


if __name__ == "__main__":
    main()
