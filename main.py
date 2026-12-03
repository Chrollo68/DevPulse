"""Prepare and summarize the AI agent productivity survey dataset."""

import shutil
from pathlib import Path

import pandas as pd

from src.data_loader import (
    MAIN_SHEET,
    TARGET_COLUMN,
    export_responses,
    load_responses,
    workbook_sheets,
)
from src.exploratory_analysis import create_exploratory_outputs
from src.preprocessing import split_by_provenance, validate_responses


ROOT = Path(__file__).resolve().parent
WORKBOOK_NAME = "ai_agent_productivity_200_responses.xlsx"


def prepare_project():
    """Copy the original workbook and create CSVs from the main sheet only."""
    source_workbook = ROOT / WORKBOOK_NAME
    raw_workbook = ROOT / "data" / "raw" / WORKBOOK_NAME
    processed_dir = ROOT / "data" / "processed"

    if not source_workbook.is_file():
        raise FileNotFoundError(
            "Place the original workbook at the project root: {}".format(
                source_workbook
            )
        )

    for folder in (
        raw_workbook.parent,
        processed_dir,
        ROOT / "models",
        ROOT / "outputs" / "charts",
        ROOT / "outputs" / "reports",
        ROOT / "outputs" / "metrics",
    ):
        folder.mkdir(parents=True, exist_ok=True)

    shutil.copy2(source_workbook, raw_workbook)
    sheets = workbook_sheets(raw_workbook)
    responses = load_responses(raw_workbook, sheet_name=MAIN_SHEET)
    validate_responses(responses)
    genuine, synthetic = split_by_provenance(responses)

    exports = {
        "all_responses.csv": responses,
        "genuine_responses.csv": genuine,
        "synthetic_responses.csv": synthetic,
    }
    for filename, dataframe in exports.items():
        export_responses(dataframe, processed_dir / filename)

        # Compare the CSV cell text to the source values, without type coercion
        # or combining the workbook's separate genuine/synthetic sheets.
        exported = pd.read_csv(
            processed_dir / filename,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8",
        )
        expected = dataframe.fillna("").astype(str).reset_index(drop=True)
        if not exported.equals(expected):
            raise ValueError(
                "CSV export {!r} did not preserve all source values.".format(
                    filename
                )
            )

    analysis = create_exploratory_outputs(responses, ROOT / "outputs")
    return sheets, responses, analysis


def main():
    sheets, responses, analysis = prepare_project()
    print("Project setup verified.")
    print("Workbook worksheets: {}".format(", ".join(sheets)))
    print("Main response sheet: {}".format(MAIN_SHEET))
    print("Rows: {}; columns: {}".format(len(responses), len(responses.columns)))
    print(
        "Provenance counts: {} genuine, {} synthetic".format(
            analysis["genuine_responses"], analysis["synthetic_responses"]
        )
    )
    print("Target productivity question: {}".format(TARGET_COLUMN))
    print("Target response counts (all rows, including synthetic records):")
    print(responses[TARGET_COLUMN].value_counts().to_string())
    print("Column data types:")
    print(responses.dtypes.to_string())
    print(
        "Synthetic records are for testing and demonstration only; "
        "they are not real survey participants."
    )
    print("CSV files: data/processed/all_responses.csv, "
          "data/processed/genuine_responses.csv, "
          "data/processed/synthetic_responses.csv")


if __name__ == "__main__":
    main()
