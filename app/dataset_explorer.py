"""Explore and export only aggregated, small-cell-suppressed survey results."""

import plotly.express as px
import streamlit as st

from app.components import MIN_PUBLIC_CELL_SIZE, page_header, render_chart, research_notice


MULTI_SELECT_QUESTIONS = {3, 7}
PRODUCTIVITY_QUESTION = (
    "32. Compared with coding without AI, how would you rate your productivity "
    "when using AI coding agents?"
)


def aggregate_question(frame, question):
    """Return a suppressed distribution, never respondent-level rows."""
    question_number = int(question.split(".", 1)[0])
    values = frame[question].dropna().astype(str)
    if question_number in MULTI_SELECT_QUESTIONS:
        values = values.str.split(r",\s*").explode().str.strip()
        values = values.loc[values.ne("")]
    counts = values.value_counts().rename_axis("Response category")
    result = counts.rename("Count").reset_index()
    total = int(values.size)
    result["Percent"] = (
        (result["Count"] / total * 100).round(1) if total else 0.0
    )
    return result.loc[result["Count"] >= MIN_PUBLIC_CELL_SIZE].reset_index(drop=True)


def serialize_aggregate_export(aggregates, question):
    """Serialize only a question label and suppressed aggregate statistics."""
    required = ["Response category", "Count", "Percent"]
    if not set(required).issubset(aggregates.columns):
        raise ValueError("Aggregate data is missing required summary columns.")
    if not aggregates.empty and aggregates["Count"].lt(MIN_PUBLIC_CELL_SIZE).any():
        raise ValueError("Aggregate data contains a category below the reporting threshold.")
    public = aggregates.loc[:, required].copy()
    public.insert(0, "Question", question)
    return public.to_csv(index=False, encoding="utf-8").encode("utf-8")


def render(survey_records):
    page_header(
        "Aggregate data explorer",
        "Explore distributions and download anonymised summaries. Individual "
        "records and free-text answers are not displayed or downloadable.",
    )
    research_notice(
        "All views are aggregated. Categories with fewer than five records are "
        "suppressed to reduce disclosure risk; totals describe this dataset and "
        "are not representative population estimates."
    )
    questions = list(survey_records.columns)
    question = st.selectbox(
        "Choose a survey question",
        questions,
        index=questions.index(PRODUCTIVITY_QUESTION),
        key="aggregate_question",
    )
    aggregate = aggregate_question(survey_records, question)
    valid_count = int(survey_records[question].notna().sum())
    if valid_count < MIN_PUBLIC_CELL_SIZE:
        st.info("Fewer than five records are available; this question is hidden.")
        return
    st.caption("Valid records for this question: {:,}.".format(valid_count))
    if aggregate.empty:
        st.info("No categories meet the minimum reporting threshold for this question.")
        return

    st.dataframe(aggregate, width="stretch", hide_index=True)
    figure = px.bar(
        aggregate,
        x="Response category",
        y="Count",
        title="Aggregated response distribution",
        color_discrete_sequence=["#22d3ee"],
        hover_data={"Percent": True},
    )
    render_chart(figure)
    st.download_button(
        "Download anonymised aggregate CSV",
        data=serialize_aggregate_export(aggregate, question),
        file_name="aggregated_ai_productivity_results.csv",
        mime="text/csv",
        width="content",
    )
