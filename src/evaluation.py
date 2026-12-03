"""Evaluate a saved classifier and write descriptive metrics."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

from src.data_loader import TARGET_COLUMN
from src.preprocessing import split_by_provenance


def evaluate_model(model_path, responses, output_path, source="genuine"):
    """Evaluate the model on the requested provenance subset."""
    artifact = joblib.load(model_path)
    model = artifact["model"]
    feature_columns = artifact["feature_columns"]

    if source == "genuine":
        evaluation_data, _ = split_by_provenance(responses)
    elif source == "synthetic":
        _, evaluation_data = split_by_provenance(responses)
    else:
        evaluation_data = responses.copy()

    missing = [
        column
        for column in feature_columns + [TARGET_COLUMN]
        if column not in evaluation_data.columns
    ]
    if missing:
        raise ValueError("Evaluation columns are missing: {}".format(missing))

    features = evaluation_data[feature_columns]
    actual = evaluation_data[TARGET_COLUMN]
    predicted = model.predict(features)
    result = {
        "evaluation_source": source,
        "evaluation_rows": int(len(evaluation_data)),
        "training_scope": artifact.get("training_scope", "unknown"),
        "accuracy": float(accuracy_score(actual, predicted)),
        "classification_report": classification_report(
            actual, predicted, output_dict=True, zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            actual, predicted, labels=model.classes_
        ).tolist(),
        "labels": [str(label) for label in model.classes_],
        "interpretation_note": (
            "The genuine sample is very small (11 responses); metrics are "
            "descriptive and not a reliable estimate of predictive performance."
            if source == "genuine"
            else (
                "Synthetic-data metrics are for pipeline demonstration only "
                "and do not establish real-world predictive performance."
            )
            if source == "synthetic"
            else (
                "This set includes synthetic records and must not be interpreted "
                "as evidence about real developers."
            )
        ),
    }

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as metrics_file:
        json.dump(result, metrics_file, indent=2, ensure_ascii=False)
        metrics_file.write("\n")
    return result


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
        help="Path to a model produced by src.train.",
    )
    parser.add_argument(
        "--source",
        choices=["genuine", "synthetic", "all"],
        default="genuine",
        help="Data provenance to evaluate against.",
    )
    parser.add_argument(
        "--metrics",
        default="outputs/metrics/evaluation.json",
        help="Output path for evaluation metrics.",
    )
    args = parser.parse_args()

    responses = pd.read_csv(args.data)
    result = evaluate_model(args.model, responses, args.metrics, args.source)
    print(
        "Accuracy on {} responses: {:.3f}".format(
            result["evaluation_rows"], result["accuracy"]
        )
    )
    print(result["interpretation_note"])


if __name__ == "__main__":
    main()
