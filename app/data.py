"""Cached access to internal research inputs and public-safe survey fields."""

import hashlib
import json
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.data_loader import (
    TARGET_COLUMN,
)


ROOT = Path(__file__).resolve().parents[1]
ALL_DATA_PATH = ROOT / "data" / "processed" / "all_responses.csv"
PROCESSED_DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "models" / "phase2"
METRICS_DIR = ROOT / "outputs" / "metrics" / "phase2"
REPORTS_DIR = ROOT / "outputs" / "reports" / "phase2"
MODEL_NAMES = [
    "dummy_most_frequent",
    "logistic_regression",
    "decision_tree",
    "random_forest",
]


def _read_csv_required(path):
    if not path.is_file():
        raise FileNotFoundError("A required research data file is missing.")
    return pd.read_csv(path, encoding="utf-8")


def prepare_public_responses(frame):
    """Keep only numbered, non-free-text questions for public aggregate views."""
    public_columns = []
    for column in frame.columns:
        match = re.match(r"^(\d+)\.", str(column))
        if match and int(match.group(1)) <= 36:
            public_columns.append(column)
    if TARGET_COLUMN not in public_columns:
        raise ValueError("The public survey view is missing its productivity question.")
    return frame.loc[:, public_columns].copy()


def _read_experiment_config():
    config_path = METRICS_DIR / "experiment_config.json"
    if not config_path.is_file():
        raise FileNotFoundError("The saved experiment configuration is missing.")
    with config_path.open(encoding="utf-8") as config_file:
        return json.load(config_file)


def _resolve_experiment_dataset_path(dataset_path):
    if not isinstance(dataset_path, str) or not dataset_path:
        raise ValueError("The saved experiment configuration has an invalid data path.")
    configured_path = Path(dataset_path.replace("\\", "/"))
    if configured_path.is_absolute():
        raise ValueError("The saved experiment configuration has an invalid data path.")
    path = (ROOT / configured_path).resolve()
    if path.parent != PROCESSED_DATA_DIR.resolve():
        raise ValueError("The saved experiment configuration has an invalid data path.")
    return path


def _load_feature_reference():
    config = _read_experiment_config()
    path = _resolve_experiment_dataset_path(config["dataset_path"])
    reference = _read_csv_required(path)
    if TARGET_COLUMN not in reference or len(reference) != config["rows"]:
        raise ValueError("The saved experiment input failed an internal validation check.")
    actual_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_hash != config["dataset_sha256"]:
        raise ValueError("The saved experiment input failed an internal integrity check.")
    return reference


@st.cache_data(show_spinner=False)
def _load_responses_cached(modified_time_ns):
    """Return a public-safe survey view and the internally verified model reference."""
    del modified_time_ns
    all_responses = _read_csv_required(ALL_DATA_PATH)
    if len(all_responses) < 200 or TARGET_COLUMN not in all_responses:
        raise ValueError("The survey data failed an internal validation check.")
    return prepare_public_responses(all_responses), _load_feature_reference()


def load_responses():
    """Load public survey records using file modification time for cache freshness."""
    if not ALL_DATA_PATH.is_file():
        raise FileNotFoundError("A required research data file is missing.")
    return _load_responses_cached(ALL_DATA_PATH.stat().st_mtime_ns)


@st.cache_data(show_spinner=False)
def load_phase2_outputs():
    """Load the actual experiment configuration, comparison, and reports."""
    comparison_path = METRICS_DIR / "model_comparison.csv"
    config_path = METRICS_DIR / "experiment_config.json"
    if not comparison_path.is_file() or not config_path.is_file():
        raise FileNotFoundError(
            "Phase 2 metrics are missing from outputs/metrics/phase2."
        )
    comparison = pd.read_csv(comparison_path)
    config = _read_experiment_config()
    reports = {}
    for model_name in MODEL_NAMES:
        report_path = REPORTS_DIR / "{}_evaluation.json".format(model_name)
        if not report_path.is_file():
            raise FileNotFoundError("Evaluation report is missing: {}".format(report_path))
        with report_path.open(encoding="utf-8") as report_file:
            reports[model_name] = json.load(report_file)
    if set(comparison["model"]) != set(MODEL_NAMES):
        raise ValueError("Model comparison CSV does not contain the four expected models.")
    return comparison, config, reports


@st.cache_resource(show_spinner="Loading saved Logistic Regression pipeline...")
def load_logistic_artifact(model_path, modified_time_ns):
    """Load and validate the already-trained model artifact; never fit it."""
    del modified_time_ns
    path = Path(model_path)
    if not path.is_file():
        raise FileNotFoundError("The saved Logistic Regression model is missing.")
    artifact = joblib.load(path)
    model = artifact.get("model")
    feature_columns = artifact.get("feature_columns")
    if not isinstance(feature_columns, list) or not feature_columns:
        raise ValueError("The saved model artifact failed an internal schema check.")
    if artifact.get("model_name") != "logistic_regression":
        raise ValueError("The selected model artifact is not Logistic Regression.")
    if artifact.get("target_column") != TARGET_COLUMN:
        raise ValueError("The saved model artifact failed an internal target check.")
    if not hasattr(model, "named_steps") or not {
        "preprocess",
        "classifier",
    }.issubset(model.named_steps):
        raise ValueError("The saved model artifact failed an internal pipeline check.")
    if not hasattr(model, "predict_proba"):
        raise ValueError("The saved model artifact failed an internal capability check.")
    return artifact
