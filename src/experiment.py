"""Compare simple classifiers on a stratified synthetic-only Q32 holdout."""

import argparse
import hashlib
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from src.data_loader import SOURCE_COLUMN, SYNTHETIC_SOURCE, TARGET_COLUMN


RANDOM_STATE = 42
TEST_SIZE = 0.2
EXPECTED_SYNTHETIC_ROWS = 189
CLASS_ORDER = [
    "Much Lower",
    "Slightly Lower",
    "About the Same",
    "Slightly Higher",
    "Much Higher",
]
EXCLUDED_FEATURES = [
    "Timestamp",
    SOURCE_COLUMN,
    "12. AI coding agents reduce the time required to complete programming tasks.",
    "13. AI coding agents allow me to complete more programming tasks in the same amount of time.",
    "14. AI coding agents help me solve programming problems faster.",
    "15. AI coding agents reduce repetitive programming work.",
    "31. Overall, how effective are AI coding agents for software development?",
    "33. Compared with manually written code, how would you rate the quality of AI-assisted code?",
]


def _preprocessing_pipeline(features):
    """Create preprocessing fitted inside each model pipeline."""
    categorical = features.select_dtypes(
        include=["object", "string", "category"]
    ).columns.tolist()
    numeric = features.select_dtypes(include=["number"]).columns.tolist()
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
    if not transformers:
        raise ValueError("No usable input features remain after exclusions.")
    return ColumnTransformer(transformers=transformers)


def _make_models(preprocessor, random_state):
    """Return the baseline and requested classifiers with fixed parameters."""
    return {
        "dummy_most_frequent": Pipeline(
            steps=[
                ("preprocess", clone(preprocessor)),
                ("classifier", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                ("preprocess", clone(preprocessor)),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=3000,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("preprocess", clone(preprocessor)),
                (
                    "classifier",
                    DecisionTreeClassifier(random_state=random_state),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocess", clone(preprocessor)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        random_state=random_state,
                        n_jobs=1,
                    ),
                ),
            ]
        ),
    }


def _write_json(path, content):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as output_file:
        json.dump(content, output_file, indent=2, ensure_ascii=False)
        output_file.write("\n")


def run_experiment(
    data_path,
    output_root=".",
    random_state=RANDOM_STATE,
    test_size=TEST_SIZE,
):
    """Train and evaluate all classifiers using the synthetic CSV only."""
    data_path = Path(str(data_path).replace("\\", "/"))
    if not data_path.is_file():
        raise FileNotFoundError("Synthetic dataset not found: {}".format(data_path))
    if not 0 < test_size < 1:
        raise ValueError("test_size must be greater than 0 and less than 1.")

    responses = pd.read_csv(data_path)
    required_columns = {TARGET_COLUMN, SOURCE_COLUMN}
    missing_columns = required_columns.difference(responses.columns)
    if missing_columns:
        raise ValueError(
            "Synthetic dataset is missing required columns: {}".format(
                sorted(missing_columns)
            )
        )
    if len(responses) != EXPECTED_SYNTHETIC_ROWS:
        raise ValueError(
            "Expected {} synthetic rows, found {}.".format(
                EXPECTED_SYNTHETIC_ROWS, len(responses)
            )
        )
    sources = responses[SOURCE_COLUMN].dropna().unique().tolist()
    if sources != [SYNTHETIC_SOURCE] or responses[SOURCE_COLUMN].isna().any():
        raise ValueError(
            "Training requires only rows labeled {!r}; found {}.".format(
                SYNTHETIC_SOURCE, sources
            )
        )
    if responses[TARGET_COLUMN].isna().any():
        raise ValueError("Q32 has missing target values.")

    class_counts = responses[TARGET_COLUMN].value_counts()
    if len(class_counts) != len(CLASS_ORDER) or set(class_counts.index) != set(
        CLASS_ORDER
    ):
        raise ValueError(
            "Expected exactly the five Q32 classes {}; found {}.".format(
                CLASS_ORDER, class_counts.to_dict()
            )
        )
    if class_counts.min() < 2:
        raise ValueError("Each Q32 class needs at least two rows for stratification.")

    excluded = [TARGET_COLUMN] + EXCLUDED_FEATURES
    missing_exclusions = [
        column for column in EXCLUDED_FEATURES if column not in responses.columns
    ]
    if missing_exclusions:
        raise ValueError(
            "Expected leakage-control columns are missing: {}".format(
                missing_exclusions
            )
        )
    features = responses.drop(columns=excluded)
    target = responses[TARGET_COLUMN]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=test_size,
        random_state=random_state,
        stratify=target,
    )
    if set(y_train.unique()) != set(CLASS_ORDER) or set(y_test.unique()) != set(
        CLASS_ORDER
    ):
        raise ValueError(
            "Stratified split did not retain every Q32 class in both partitions."
        )

    output_root = Path(output_root)
    models_dir = output_root / "models" / "phase2"
    metrics_dir = output_root / "outputs" / "metrics" / "phase2"
    reports_dir = output_root / "outputs" / "reports" / "phase2"
    models_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    try:
        dataset_path = data_path.resolve().relative_to(output_root.resolve()).as_posix()
    except ValueError:
        dataset_path = data_path.resolve().as_posix()

    config = {
        "experiment": "Phase 2 synthetic-only Q32 classifier comparison",
        "dataset_path": dataset_path,
        "dataset_sha256": hashlib.sha256(data_path.read_bytes()).hexdigest(),
        "provenance": SYNTHETIC_SOURCE,
        "rows": int(len(responses)),
        "target_column": TARGET_COLUMN,
        "random_state": int(random_state),
        "test_size": float(test_size),
        "stratified": True,
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "class_order": CLASS_ORDER,
        "class_counts": {
            str(label): int(count) for label, count in class_counts.items()
        },
        "train_class_counts": {
            str(label): int(count) for label, count in y_train.value_counts().items()
        },
        "test_class_counts": {
            str(label): int(count) for label, count in y_test.value_counts().items()
        },
        "excluded_features": excluded,
        "input_features": features.columns.tolist(),
        "categorical_features": features.select_dtypes(
            include=["object", "string", "category"]
        ).columns.tolist(),
        "numeric_features": features.select_dtypes(
            include=["number"]
        ).columns.tolist(),
        "preprocessing": {
            "categorical": [
                "most-frequent imputation",
                "one-hot encoding with unknown categories ignored",
            ],
            "numeric": ["median imputation", "standard scaling"],
            "fit_scope": "training partition only, within sklearn pipelines",
        },
        "models": {
            "dummy_most_frequent": {"strategy": "most_frequent"},
            "logistic_regression": {
                "max_iter": 3000,
                "random_state": int(random_state),
            },
            "decision_tree": {"random_state": int(random_state)},
            "random_forest": {
                "n_estimators": 200,
                "random_state": int(random_state),
                "n_jobs": 1,
            },
        },
        "metrics": [
            "accuracy",
            "macro_precision",
            "macro_recall",
            "macro_f1",
            "confusion_matrix",
        ],
        "scikit_learn_version": sklearn.__version__,
        "limitations": [
            "All 189 records are synthetic; results do not demonstrate real-world predictive accuracy.",
            "The 38-row test partition is small; its least common class has only a few test examples.",
            "Survey answers may be correlated or synthetic-generation-consistent even after target-adjacent fields are excluded.",
            "A single random holdout is not a robust estimate of performance on new populations.",
        ],
    }
    _write_json(metrics_dir / "experiment_config.json", config)

    preprocessor = _preprocessing_pipeline(x_train)
    models = _make_models(preprocessor, random_state)
    comparison = []
    for model_name, model in models.items():
        model.fit(x_train, y_train)
        prediction = model.predict(x_test)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_test,
            prediction,
            labels=CLASS_ORDER,
            average="macro",
            zero_division=0,
        )
        metrics = {
            "model": model_name,
            "accuracy": float(accuracy_score(y_test, prediction)),
            "macro_precision": float(precision),
            "macro_recall": float(recall),
            "macro_f1": float(f1),
        }
        matrix = confusion_matrix(y_test, prediction, labels=CLASS_ORDER).tolist()
        report = classification_report(
            y_test,
            prediction,
            labels=CLASS_ORDER,
            output_dict=True,
            zero_division=0,
        )
        report_document = {
            **metrics,
            "target_column": TARGET_COLUMN,
            "evaluation_rows": int(len(y_test)),
            "labels": CLASS_ORDER,
            "confusion_matrix": matrix,
            "classification_report": report,
            "interpretation_note": (
                "Synthetic-only holdout result; it is not evidence of "
                "real-world predictive accuracy."
            ),
        }
        _write_json(reports_dir / "{}_evaluation.json".format(model_name), report_document)
        joblib.dump(
            {
                "model": model,
                "model_name": model_name,
                "target_column": TARGET_COLUMN,
                "feature_columns": features.columns.tolist(),
                "training_rows": int(len(x_train)),
                "training_provenance": SYNTHETIC_SOURCE,
                "random_state": int(random_state),
            },
            models_dir / "{}.joblib".format(model_name),
        )
        comparison.append(metrics)

    comparison_frame = pd.DataFrame(comparison)
    comparison_frame.to_csv(
        metrics_dir / "model_comparison.csv", index=False, float_format="%.6f"
    )
    _write_json(
        metrics_dir / "model_comparison.json",
        {
            "experiment": config["experiment"],
            "target_column": TARGET_COLUMN,
            "random_state": int(random_state),
            "test_rows": int(len(y_test)),
            "provenance": SYNTHETIC_SOURCE,
            "results": comparison,
            "interpretation_note": (
                "These synthetic-only results are for pipeline experimentation "
                "and do not demonstrate real-world predictive accuracy."
            ),
        },
    )
    return config, comparison


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data",
        default="data/processed/synthetic_responses.csv",
        help="Synthetic-only CSV path; genuine responses are not used.",
    )
    parser.add_argument(
        "--output-root",
        default=".",
        help="Project root under which models and reports will be saved.",
    )
    args = parser.parse_args()
    config, comparison = run_experiment(args.data, args.output_root)
    print(
        "Trained/evaluated {} models on {} synthetic training rows and "
        "{} synthetic test rows (seed={}, stratified={}).".format(
            len(comparison),
            config["train_rows"],
            config["test_rows"],
            config["random_state"],
            config["stratified"],
        )
    )
    print(pd.DataFrame(comparison).to_string(index=False))
    print(
        "Reports, metrics, and models saved under outputs/ and models/phase2/. "
        "Synthetic performance is not real-world evidence."
    )


if __name__ == "__main__":
    main()
