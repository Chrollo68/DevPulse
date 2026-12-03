"""Aggregated relationships between developer attributes and AI perceptions."""

import plotly.express as px
import streamlit as st

from app.components import (
    CLASS_ORDER,
    MIN_PUBLIC_CELL_SIZE,
    apply_characteristic_filters,
    page_header,
    render_chart,
    research_notice,
)


Q_EXPERIENCE = "2. How many years of programming experience do you have?"
Q_ADOPTION = "6. Have you used AI tools for programming?"
Q_SKILL = "4. How would you rate your overall programming skill?"
Q_AI_FREQUENCY = "8. How frequently do you use AI for programming?"
Q_AGENT_FREQUENCY = (
    "9. How frequently do you use AI agents capable of performing multiple coding tasks autonomously?"
)
Q_ASSISTED_WORK = "11. How much of your programming work is currently assisted by AI?"
Q_PRODUCTIVITY = (
    "32. Compared with coding without AI, how would you rate your productivity "
    "when using AI coding agents?"
)
Q_SMALL_TRUST = (
    "34. How much would you trust an AI coding agent to independently implement "
    "a small software feature?"
)
Q_COMPLETE_TRUST = (
    "35. How much would you trust an AI coding agent to independently implement "
    "a complete software feature?"
)
Q_ROLE = "1. What is your current role?"


def _suppressed_counts(data, dimensions):
    counts = data.groupby(dimensions, dropna=False).size().reset_index(name="Records")
    return counts.loc[counts["Records"] >= MIN_PUBLIC_CELL_SIZE]


def _heatmap(data, x, y, title):
    counts = _suppressed_counts(data.dropna(subset=[x, y]), [x, y])
    if counts.empty:
        st.info("Categories are hidden when fewer than five records share a value.")
        return
    figure = px.density_heatmap(
        counts,
        x=x,
        y=y,
        z="Records",
        histfunc="sum",
        text_auto=True,
        title=title,
        color_continuous_scale=["#172238", "#5269cc", "#22d3ee"],
        labels={x: "Response group", y: "Self-reported productivity"},
    )
    render_chart(figure)


def _adoption_by_experience(data):
    counts = _suppressed_counts(
        data.dropna(subset=[Q_EXPERIENCE, Q_ADOPTION]),
        [Q_EXPERIENCE, Q_ADOPTION],
    )
    if counts.empty:
        st.info("Categories are hidden when fewer than five records share a value.")
        return
    figure = px.bar(
        counts,
        x=Q_EXPERIENCE,
        y="Records",
        color=Q_ADOPTION,
        barmode="group",
        title="AI coding-tool adoption by programming experience",
        labels={Q_EXPERIENCE: "Programming experience", Q_ADOPTION: "Has used AI"},
        color_discrete_sequence=["#a78bfa", "#22d3ee"],
    )
    render_chart(figure)


def _agent_trust(data):
    records = data[[Q_AGENT_FREQUENCY, Q_SMALL_TRUST, Q_COMPLETE_TRUST]].dropna().copy()
    records["Mean trust rating"] = records[[Q_SMALL_TRUST, Q_COMPLETE_TRUST]].mean(axis=1)
    summary = (
        records.groupby(Q_AGENT_FREQUENCY, dropna=False)["Mean trust rating"]
        .agg(["mean", "count"])
        .reset_index()
    )
    summary = summary.loc[summary["count"] >= MIN_PUBLIC_CELL_SIZE]
    if summary.empty:
        st.info("Categories are hidden when fewer than five records share a value.")
        return
    figure = px.bar(
        summary,
        x=Q_AGENT_FREQUENCY,
        y="mean",
        text="count",
        title="Average trust rating by agent-usage frequency",
        labels={
            Q_AGENT_FREQUENCY: "Agent usage frequency",
            "mean": "Average trust rating",
            "count": "Records",
        },
        color_discrete_sequence=["#22d3ee"],
    )
    figure.update_traces(
        customdata=summary[["count"]],
        hovertemplate=(
            "Usage: %{x}<br>Average rating: %{y:.2f}"
            "<br>Records: %{customdata[0]}<extra></extra>"
        ),
    )
    render_chart(figure)


def _role_comparison(data):
    counts = _suppressed_counts(
        data.dropna(subset=[Q_ROLE, Q_PRODUCTIVITY]),
        [Q_ROLE, Q_PRODUCTIVITY],
    )
    if counts.empty:
        st.info("Categories are hidden when fewer than five records share a value.")
        return
    figure = px.bar(
        counts,
        x=Q_ROLE,
        y="Records",
        color=Q_PRODUCTIVITY,
        barmode="stack",
        category_orders={Q_PRODUCTIVITY: CLASS_ORDER},
        title="Self-reported productivity categories by developer role",
        labels={Q_ROLE: "Developer role", Q_PRODUCTIVITY: "Q32 response"},
        color_discrete_sequence=[
            "#64748b",
            "#60a5fa",
            "#a78bfa",
            "#22d3ee",
            "#34d399",
        ],
    )
    figure.update_xaxes(tickangle=-20)
    render_chart(figure)


def render(survey_records):
    page_header(
        "Developer insights",
        "Explore aggregate relationships between developer characteristics, "
        "AI adoption, and self-reported outcomes.",
    )
    research_notice(
        "Counts refer to records in a non-representative research dataset. "
        "Cells under five are suppressed. These descriptive associations do "
        "not establish causal effects."
    )
    data = apply_characteristic_filters(survey_records, "insights")
    if len(data) < MIN_PUBLIC_CELL_SIZE:
        st.info("This filter is too narrow to display; at least five records are required.")
        return
    st.caption("Records included after filters: {:,}.".format(len(data)))

    st.subheader("Adoption and reported productivity")
    _adoption_by_experience(data)
    _heatmap(data, Q_SKILL, Q_PRODUCTIVITY, "Programming skill and Q32 response counts")
    _heatmap(
        data,
        Q_AI_FREQUENCY,
        Q_PRODUCTIVITY,
        "AI programming usage frequency and Q32 response counts",
    )
    _heatmap(
        data,
        Q_ASSISTED_WORK,
        Q_PRODUCTIVITY,
        "AI-assisted work share and Q32 response counts",
    )

    st.subheader("Agent frequency, trust, and developer groups")
    _agent_trust(data)
    _role_comparison(data)
    st.markdown(
        '<div class="surface"><b>Interpretation guardrail</b><br>'
        '<span class="small-muted">The charts describe aggregate associations '
        'and response frequencies. They do not establish that AI use caused a '
        'productivity or trust outcome.</span></div>',
        unsafe_allow_html=True,
    )
