"""Reusable layout, privacy-aware aggregation, and Plotly helpers."""

import re

import plotly.express as px
import streamlit as st

MIN_PUBLIC_CELL_SIZE = 5
CLASS_ORDER = [
    "Much Lower",
    "Slightly Lower",
    "About the Same",
    "Slightly Higher",
    "Much Higher",
]
COLOR_SEQUENCE = ["#a78bfa", "#60a5fa", "#22d3ee", "#34d399", "#fbbf24"]


def page_header(title, subtitle, eyebrow="AI PRODUCTIVITY INTELLIGENCE"):
    st.markdown(
        '<div class="section-kicker">{}</div>'.format(eyebrow),
        unsafe_allow_html=True,
    )
    st.title(title)
    st.markdown('<p class="small-muted">{}</p>'.format(subtitle), unsafe_allow_html=True)


def research_notice(text, warning=False):
    kind = "notice warning" if warning else "notice"
    st.markdown(
        '<div class="{}">{}</div>'.format(kind, text),
        unsafe_allow_html=True,
    )


def apply_characteristic_filters(frame, key_prefix):
    """Apply common interactive respondent filters without altering source data."""
    q_role = "1. What is your current role?"
    q_experience = "2. How many years of programming experience do you have?"
    q_ai_use = "6. Have you used AI tools for programming?"
    columns = st.columns(3)
    filters = [
        (q_role, "Role", columns[0]),
        (q_experience, "Programming experience", columns[1]),
        (q_ai_use, "Used AI coding tools", columns[2]),
    ]
    filtered = frame.copy()
    for question, label, column in filters:
        if question not in filtered:
            continue
        counts = filtered[question].dropna().astype(str).value_counts()
        values = sorted(counts[counts >= MIN_PUBLIC_CELL_SIZE].index.tolist())
        selected = column.multiselect(
            label,
            values,
            key="{}_{}".format(key_prefix, label.lower().replace(" ", "_")),
        )
        if selected:
            filtered = filtered.loc[filtered[question].astype(str).isin(selected)]
    return filtered


def suppress_small_counts(counts, value_column="Responses"):
    """Remove small categories before they reach a public chart or table."""
    return counts.loc[counts[value_column] >= MIN_PUBLIC_CELL_SIZE].copy()


def pretty_value(value):
    """Render a likely damaged dash visibly without changing the stored value."""
    return str(value).replace("\ufffd", "–")


def _plot_layout(figure, height=360):
    figure.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"family": "DM Sans, sans-serif", "color": "#d8e1ef"},
        title_font_color="#e7edf7",
        height=height,
        margin={"l": 8, "r": 8, "t": 48, "b": 12},
        legend_title_text="",
    )
    figure.update_xaxes(showgrid=False, automargin=True)
    figure.update_xaxes(tickfont_color="#cbd5e1", title_font_color="#cbd5e1")
    figure.update_yaxes(
        gridcolor="rgba(148,163,184,.13)",
        automargin=True,
        tickfont_color="#cbd5e1",
        title_font_color="#cbd5e1",
    )
    return figure


def render_chart(figure, key=None, height=None):
    if height is not None:
        figure.update_layout(height=height)
    _plot_layout(figure, height or figure.layout.height or 360)
    st.plotly_chart(figure, width="stretch", key=key)


def count_bar(frame, column, label, title=None, top_n=None):
    """Plot an aggregated category distribution with small cells suppressed."""
    if frame.empty or column not in frame:
        st.info("No records are available for this selection.")
        return
    data = frame[column].dropna().astype(str)
    if top_n:
        included = data.value_counts().head(top_n).index
        data = data.loc[data.isin(included)]
    counts = data.value_counts().rename_axis(column).reset_index(name="Responses")
    counts = suppress_small_counts(counts)
    if counts.empty:
        st.info("Categories are hidden when fewer than five records share a value.")
        return
    figure = px.bar(
        counts,
        x=column,
        y="Responses",
        title=title or label,
        color_discrete_sequence=COLOR_SEQUENCE,
        labels={column: label},
        hover_data={"Responses": True},
    )
    figure.update_xaxes(tickangle=-20)
    render_chart(figure)


def multi_choice_bar(frame, column, label, title, top_n=12):
    """Count individual comma-separated choices without rewriting stored data."""
    if frame.empty or column not in frame:
        st.info("No records are available for this selection.")
        return
    choices = frame[column].dropna().astype(str).str.split(r",\s*").explode()
    choices = choices.str.strip()
    choices = choices.loc[choices.ne("")]
    top_choices = choices.value_counts().head(top_n).index
    counts = choices.loc[choices.isin(top_choices)].value_counts()
    counts = counts.rename_axis(column).reset_index(name="Responses")
    counts = suppress_small_counts(counts)
    if counts.empty:
        st.info("Categories are hidden when fewer than five records share a value.")
        return
    figure = px.bar(
        counts,
        x=column,
        y="Responses",
        title=title,
        color_discrete_sequence=COLOR_SEQUENCE,
        labels={column: label},
    )
    figure.update_xaxes(tickangle=-20)
    render_chart(figure)


def question_number(column):
    match = re.match(r"(\d+)\.", str(column))
    return int(match.group(1)) if match else None


