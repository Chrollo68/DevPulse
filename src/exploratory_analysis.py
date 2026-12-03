"""Create provenance-aware descriptive summaries and charts."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.data_loader import SOURCE_COLUMN, TARGET_COLUMN
from src.preprocessing import split_by_provenance


def create_exploratory_outputs(responses, output_root):
    """Write a provenance summary and a genuine-only target chart."""
    output_root = Path(output_root)
    charts_dir = output_root / "charts"
    reports_dir = output_root / "reports"
    charts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    genuine, synthetic = split_by_provenance(responses)
    summary = {
        "total_responses": int(len(responses)),
        "genuine_responses": int(len(genuine)),
        "synthetic_responses": int(len(synthetic)),
        "target_question": TARGET_COLUMN,
        "genuine_target_distribution": {
            str(label): int(count)
            for label, count in genuine[TARGET_COLUMN].value_counts(
                dropna=False
            ).items()
        },
        "interpretation_note": (
            "Use genuine responses for descriptive reporting. Synthetic records "
            "are for testing and demonstration only, not evidence about real "
            "developers."
        ),
    }
    report_path = reports_dir / "dataset_summary.json"
    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump(summary, report_file, indent=2, ensure_ascii=False)
        report_file.write("\n")

    source_counts = responses[SOURCE_COLUMN].value_counts()
    ax = source_counts.plot(kind="bar", color=["#4472C4", "#ED7D31"])
    ax.set_title("Responses by provenance")
    ax.set_xlabel("Response source")
    ax.set_ylabel("Count")
    ax.tick_params(axis="x", labelrotation=15)
    plt.tight_layout()
    plt.savefig(charts_dir / "response_provenance.png", dpi=150)
    plt.close()

    genuine[TARGET_COLUMN].value_counts().reindex(
        ["Much Lower", "Slightly Lower", "About the Same", "Slightly Higher", "Much Higher"],
        fill_value=0,
    ).plot(kind="bar", color="#4472C4")
    plt.title("Self-reported productivity (11 genuine responses only)")
    plt.xlabel("Productivity compared with coding without AI")
    plt.ylabel("Genuine response count")
    plt.xticks(rotation=20, ha="right")
    plt.tight_layout()
    plt.savefig(charts_dir / "genuine_productivity_responses.png", dpi=150)
    plt.close()

    return summary
