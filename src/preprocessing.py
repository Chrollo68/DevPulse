"""Validate the source records and split by their existing provenance labels."""

from collections import Counter

from src.data_loader import (
    GENUINE_SOURCE,
    SOURCE_COLUMN,
    SYNTHETIC_SOURCE,
    TARGET_COLUMN,
)


EXPECTED_COUNTS = {
    GENUINE_SOURCE: 11,
    SYNTHETIC_SOURCE: 189,
}


def validate_responses(responses, expected_counts=EXPECTED_COUNTS):
    """Raise an explicit error if required fields or expected counts are absent."""
    missing_columns = [
        column
        for column in (SOURCE_COLUMN, TARGET_COLUMN)
        if column not in responses.columns
    ]
    if missing_columns:
        raise ValueError("Required columns are missing: {}".format(missing_columns))

    actual_counts = Counter(responses[SOURCE_COLUMN].dropna().astype(str))
    if responses[SOURCE_COLUMN].isna().any():
        raise ValueError("Some responses have no provenance label.")
    if dict(actual_counts) != expected_counts:
        raise ValueError(
            "Unexpected response provenance counts. Expected {}, found {}.".format(
                expected_counts, dict(actual_counts)
            )
        )
    if len(responses) != sum(expected_counts.values()):
        raise ValueError(
            "Expected {} responses, found {}.".format(
                sum(expected_counts.values()), len(responses)
            )
        )
    if responses[TARGET_COLUMN].isna().any():
        raise ValueError("The target productivity question has missing responses.")


def split_by_provenance(responses):
    """Return genuine and synthetic subsets from the main sheet dataframe."""
    genuine = responses.loc[responses[SOURCE_COLUMN] == GENUINE_SOURCE].copy()
    synthetic = responses.loc[responses[SOURCE_COLUMN] == SYNTHETIC_SOURCE].copy()
    return genuine, synthetic
