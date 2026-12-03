"""Load and export the response data from the source workbook."""

from pathlib import Path

import pandas as pd


MAIN_SHEET = "All 200 Responses"
GENUINE_SOURCE = "Genuine - user-provided survey response"
SYNTHETIC_SOURCE = "Synthetic - generated for demonstration/testing"
SOURCE_COLUMN = "response_source"
TARGET_COLUMN = (
    "32. Compared with coding without AI, how would you rate your "
    "productivity when using AI coding agents?"
)


def workbook_sheets(workbook_path):
    """Return worksheet names in workbook order."""
    workbook_path = Path(workbook_path)
    if not workbook_path.is_file():
        raise FileNotFoundError("Workbook not found: {}".format(workbook_path))
    with pd.ExcelFile(workbook_path, engine="openpyxl") as workbook:
        return workbook.sheet_names


def load_responses(workbook_path, sheet_name=MAIN_SHEET):
    """Read only the main responses sheet; do not append the split sheets."""
    workbook_path = Path(workbook_path)
    if not workbook_path.is_file():
        raise FileNotFoundError("Workbook not found: {}".format(workbook_path))
    sheets = workbook_sheets(workbook_path)
    if sheet_name not in sheets:
        raise ValueError(
            "Worksheet {!r} is missing from {!s}. Available sheets: {}".format(
                sheet_name, workbook_path, sheets
            )
        )
    return pd.read_excel(
        workbook_path,
        sheet_name=sheet_name,
        engine="openpyxl",
    )


def export_responses(responses, output_path):
    """Export a dataframe without its pandas index."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    responses.to_csv(output_path, index=False, encoding="utf-8")
