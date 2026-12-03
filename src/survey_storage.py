"""Questionnaire schema, validation, and persistent CSV storage."""

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
import tempfile
import threading

import pandas as pd

from src.data_loader import GENUINE_SOURCE, SOURCE_COLUMN, TARGET_COLUMN


ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = ROOT / "data" / "processed"
ALL_RESPONSES_FILENAME = "all_responses.csv"
GENUINE_RESPONSES_FILENAME = "genuine_responses.csv"
USER_SUBMISSIONS_FILENAME = "user_submissions.csv"

LIKERT_OPTIONS = (
    "1 — Strongly Disagree",
    "2 — Disagree",
    "3 — Neutral",
    "4 — Agree",
    "5 — Strongly Agree",
)

_STORAGE_LOCK = threading.Lock()


@dataclass(frozen=True)
class QuestionSpec:
    """Definition for a single survey question matching the source Google Form."""

    column: str
    kind: str  # "single", "multi", "scale", "text"
    options: tuple[str, ...] = ()
    min_value: int = 1
    max_value: int = 5
    min_label: str = ""
    max_label: str = ""


@dataclass(frozen=True)
class ModuleSpec:
    """Section grouping for the 38-question AI productivity survey."""

    title: str
    description: str
    questions: tuple[QuestionSpec, ...]


SURVEY_MODULES: tuple[ModuleSpec, ...] = (
    ModuleSpec(
        title="Module 1 — Developer Profile & Experience",
        description="This section collects information about your programming background.",
        questions=(
            QuestionSpec(
                column="1. What is your current role?",
                kind="single",
                options=(
                    "Undergraduate Student",
                    "Postgraduate Student",
                    "Software Developer",
                    "Freelancer",
                    "Researcher",
                    "Teacher/Professor",
                    "Other",
                ),
            ),
            QuestionSpec(
                column="2. How many years of programming experience do you have?",
                kind="single",
                options=(
                    "Less than 1 year",
                    "1–2 years",
                    "2–4 years",
                    "4–6 years",
                    "More than 6 years",
                ),
            ),
            QuestionSpec(
                column="3. Which programming areas do you have experience with?",
                kind="multi",
                options=(
                    "Web Development",
                    "Android Development",
                    "Flutter / Cross-platform Development",
                    "Backend Development",
                    "Data Science / Machine Learning",
                    "AI / LLM Development",
                    "Game Development",
                    "Desktop Development",
                    "Other",
                ),
            ),
            QuestionSpec(
                column="4. How would you rate your overall programming skill?",
                kind="scale",
                min_value=1,
                max_value=5,
                min_label="Beginner",
                max_label="Advanced",
            ),
            QuestionSpec(
                column="5. How frequently do you work on programming projects?",
                kind="single",
                options=(
                    "Rarely",
                    "Occasionally",
                    "Weekly",
                    "Several times a week",
                    "Daily",
                ),
            ),
        ),
    ),
    ModuleSpec(
        title="Module 2 — AI Coding Agent Usage",
        description=(
            "This section measures your experience and usage of AI-assisted "
            "programming and autonomous coding agents."
        ),
        questions=(
            QuestionSpec(
                column="6. Have you used AI tools for programming?",
                kind="single",
                options=("Yes", "No"),
            ),
            QuestionSpec(
                column="7. Which AI coding tools have you used?",
                kind="multi",
                options=(
                    "ChatGPT",
                    "GitHub Copilot",
                    "Claude / Claude Code",
                    "Gemini / Gemini CLI",
                    "Cursor",
                    "Windsurf",
                    "Cline / Roo Code",
                    "Other",
                ),
            ),
            QuestionSpec(
                column="8. How frequently do you use AI for programming?",
                kind="scale",
                min_value=1,
                max_value=5,
                min_label="Never",
                max_label="Very Frequently",
            ),
            QuestionSpec(
                column=(
                    "9. How frequently do you use AI agents capable of performing "
                    "multiple coding tasks autonomously?"
                ),
                kind="single",
                options=("Never", "Rarely", "Sometimes", "Often", "Very Often"),
            ),
            QuestionSpec(
                column="10. What do you mainly use AI coding tools for?",
                kind="multi",
                options=(
                    "Code generation",
                    "Debugging",
                    "Code explanation",
                    "Refactoring",
                    "Testing",
                    "Documentation",
                    "UI development",
                    "API integration",
                    "Database development",
                    "Project architecture",
                    "Complete feature development",
                    "Other",
                ),
            ),
            QuestionSpec(
                column="11. How much of your programming work is currently assisted by AI?",
                kind="single",
                options=("0%", "1–25%", "26–50%", "51–75%", "76–100%"),
            ),
        ),
    ),
    ModuleSpec(
        title="Module 3 — Productivity, Quality & Reliability",
        description=(
            "For each statement, select the option that best represents your "
            "experience (1 = Strongly Disagree to 5 = Strongly Agree)."
        ),
        questions=tuple(
            QuestionSpec(column=column, kind="single", options=LIKERT_OPTIONS)
            for column in (
                "12. AI coding agents reduce the time required to complete programming tasks.",
                "13. AI coding agents allow me to complete more programming tasks in the same amount of time.",
                "14. AI coding agents help me solve programming problems faster.",
                "15. AI coding agents reduce repetitive programming work.",
                "16. AI-generated code generally meets my functional requirements.",
                "17. AI assistance improves the quality of my final code.",
                "18. AI-generated code is generally maintainable and understandable.",
                "19. AI coding agents frequently generate code containing errors or bugs.",
                "20. I need to significantly modify AI-generated code before using it.",
                "21. I verify AI-generated code before integrating it into my project.",
            )
        ),
    ),
    ModuleSpec(
        title="Module 4 — Learning, Trust & AI Dependency",
        description=(
            "Rate how strongly you agree with each statement "
            "(1 = Strongly Disagree to 5 = Strongly Agree)."
        ),
        questions=tuple(
            QuestionSpec(column=column, kind="single", options=LIKERT_OPTIONS)
            for column in (
                "22. AI coding tools help me understand unfamiliar programming concepts.",
                "23. AI assistance helps me learn new technologies faster.",
                "24. AI coding agents have improved my problem-solving ability.",
                "25. I trust AI-generated code to be technically correct.",
                "26. I can identify when AI-generated code is incorrect.",
                "27. I feel dependent on AI tools when solving programming problems.",
                "28. Excessive use of AI coding agents may reduce a developer's programming skills.",
                "29. I would be comfortable solving a programming problem without AI assistance.",
                "30. Human review is necessary when using AI coding agents.",
            )
        ),
    ),
    ModuleSpec(
        title="Module 5 — Overall Effectiveness & ML Target",
        description=(
            "This section measures your overall assessment of AI coding agents "
            "and serves as the outcome section for research analysis."
        ),
        questions=(
            QuestionSpec(
                column="31. Overall, how effective are AI coding agents for software development?",
                kind="scale",
                min_value=1,
                max_value=10,
                min_label="Not effective at all",
                max_label="Extremely effective",
            ),
            QuestionSpec(
                column=TARGET_COLUMN,
                kind="single",
                options=(
                    "Much Lower",
                    "Slightly Lower",
                    "About the Same",
                    "Slightly Higher",
                    "Much Higher",
                ),
            ),
            QuestionSpec(
                column="33. Compared with manually written code, how would you rate the quality of AI-assisted code?",
                kind="single",
                options=(
                    "Much Worse",
                    "Slightly Worse",
                    "About the Same",
                    "Slightly Better",
                    "Much Better",
                ),
            ),
            QuestionSpec(
                column="34. How much would you trust an AI coding agent to independently implement a small software feature?",
                kind="scale",
                min_value=1,
                max_value=5,
                min_label="Would not trust it",
                max_label="Would completely trust it",
            ),
            QuestionSpec(
                column="35. How much would you trust an AI coding agent to independently implement a complete software feature?",
                kind="scale",
                min_value=1,
                max_value=5,
                min_label="Would not trust it",
                max_label="Would completely trust it",
            ),
            QuestionSpec(
                column="36. Do you believe AI coding agents improve overall software development?",
                kind="single",
                options=(
                    "Definitely No",
                    "Probably No",
                    "Neutral",
                    "Probably Yes",
                    "Definitely Yes",
                ),
            ),
            QuestionSpec(
                column="37. What is the biggest advantage of AI coding agents?",
                kind="text",
            ),
            QuestionSpec(
                column="38. What is the biggest limitation or risk of AI coding agents?",
                kind="text",
            ),
        ),
    ),
)

ALL_QUESTION_SPECS: tuple[QuestionSpec, ...] = tuple(
    question for module in SURVEY_MODULES for question in module.questions
)

EXPECTED_COLUMNS: tuple[str, ...] = (
    "Timestamp",
    *(question.column for question in ALL_QUESTION_SPECS),
    SOURCE_COLUMN,
)


def _normalize_question_value(spec: QuestionSpec, raw_value):
    """Validate and normalize a single question input to its CSV storage format."""
    if spec.kind == "single":
        if raw_value is None:
            return None, "Please select an option for: {}".format(spec.column)
        value = str(raw_value).strip()
        if value not in spec.options:
            return None, "Invalid selection for: {}".format(spec.column)
        return value, None

    if spec.kind == "multi":
        if isinstance(raw_value, (list, tuple, set)):
            items = [str(item).strip() for item in raw_value if str(item).strip()]
        elif isinstance(raw_value, str):
            items = [item.strip() for item in raw_value.split(",") if item.strip()]
        else:
            items = []
        if not items:
            return None, "Please choose at least one option for: {}".format(spec.column)
        invalid = [item for item in items if item not in spec.options]
        if invalid:
            return None, "Invalid option(s) {} for: {}".format(invalid, spec.column)
        # Preserve canonical option order while removing duplicates.
        ordered = [option for option in spec.options if option in set(items)]
        return ", ".join(ordered), None

    if spec.kind == "scale":
        if raw_value is None or isinstance(raw_value, bool):
            return None, "Please select a rating for: {}".format(spec.column)
        try:
            numeric = int(raw_value)
        except (TypeError, ValueError):
            return None, "Rating must be an integer for: {}".format(spec.column)
        if not spec.min_value <= numeric <= spec.max_value:
            return None, "Rating for {} must be between {} and {}.".format(
                spec.column, spec.min_value, spec.max_value
            )
        return numeric, None

    if spec.kind == "text":
        text = "" if raw_value is None else str(raw_value).strip()
        if not text:
            return None, "Please enter a response for: {}".format(spec.column)
        return text, None

    raise ValueError("Unsupported question kind: {}".format(spec.kind))


def validate_questionnaire_submission(payload):
    """Validate all 38 survey responses and return (normalized_answers, errors)."""
    normalized = {}
    errors = []
    for spec in ALL_QUESTION_SPECS:
        value, error = _normalize_question_value(spec, payload.get(spec.column))
        if error:
            errors.append(error)
        else:
            normalized[spec.column] = value
    return normalized, errors


def _format_timestamp(moment=None):
    now = moment or datetime.now()
    return "{}/{}/{} {}".format(now.month, now.day, now.year, now.strftime("%H:%M:%S"))


def _write_dataframe_atomically(dataframe, target_path):
    """Write CSV atomically via a temporary file in the same directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=target_path.stem + "_",
        suffix=".tmp",
        dir=str(target_path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        dataframe.to_csv(tmp_path, index=False, encoding="utf-8")
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def _append_row_to_csv(csv_path, row_dict):
    """Append one 40-column record to a CSV file while preserving exact headers."""
    row_frame = pd.DataFrame([row_dict], columns=list(EXPECTED_COLUMNS))
    if csv_path.is_file():
        existing = pd.read_csv(csv_path, encoding="utf-8")
        if tuple(existing.columns) != EXPECTED_COLUMNS:
            raise ValueError(
                "Target CSV {!s} does not match expected survey columns.".format(csv_path)
            )
        updated = pd.concat([existing, row_frame], ignore_index=True)
    else:
        updated = row_frame
    _write_dataframe_atomically(updated, csv_path)
    return int(len(updated))


def save_questionnaire_response(payload, processed_dir=None):
    """Validate and persist a completed questionnaire response to CSV storage."""
    normalized, errors = validate_questionnaire_submission(payload)
    if errors:
        raise ValueError("; ".join(errors))

    storage_dir = Path(processed_dir) if processed_dir is not None else PROCESSED_DIR
    timestamp = _format_timestamp()
    record = {
        "Timestamp": timestamp,
        **normalized,
        SOURCE_COLUMN: GENUINE_SOURCE,
    }

    with _STORAGE_LOCK:
        total_records = _append_row_to_csv(
            storage_dir / ALL_RESPONSES_FILENAME, record
        )
        _append_row_to_csv(storage_dir / GENUINE_RESPONSES_FILENAME, record)
        user_submissions_total = _append_row_to_csv(
            storage_dir / USER_SUBMISSIONS_FILENAME, record
        )

    return {
        "timestamp": timestamp,
        "total_records": total_records,
        "submitted_records": user_submissions_total,
    }

