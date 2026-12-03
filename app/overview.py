"""Research landing page and aggregated project summary."""

import plotly.express as px
import streamlit as st

from app.components import page_header, research_notice, render_chart

Q_PRODUCTIVITY = (
    "32. Compared with coding without AI, how would you rate your productivity "
    "when using AI coding agents?"
)


def render(all_responses, comparison):
    best = comparison.sort_values("macro_f1", ascending=False).iloc[0]
    best_name = {
        "logistic_regression": "Logistic Regression",
        "decision_tree": "Decision Tree",
        "random_forest": "Random Forest",
        "dummy_most_frequent": "Dummy Classifier",
    }.get(best["model"], str(best["model"]))

    st.markdown(
        """
        <div class="hero">
          <div class="eyebrow">MSc IT research · interactive analytics</div>
          <h1>AI Productivity Intelligence</h1>
          <p>Explore how developers report using AI coding agents, how those
          perceptions vary across groups, and how an experimental model
          classifies self-reported productivity.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    research_notice(
        "<strong>Interpretation:</strong> this non-representative research "
        "dataset is intended for demonstration and descriptive analysis. "
        "Record totals do not represent verified participant counts; model "
        "results are not validated real-world predictive accuracy.",
        warning=True,
    )

    columns = st.columns(3)
    columns[0].metric("Records in research dataset", "{:,}".format(len(all_responses)))
    columns[1].metric("Models evaluated", str(len(comparison)))
    columns[2].metric("Best macro F1", "{:.3f}".format(best["macro_f1"]), best_name)

    left, right = st.columns([1.2, 1])
    with left:
        st.subheader("Research focus")
        st.markdown(
            """
            - How do respondents describe AI coding-tool adoption and use?
            - How does self-reported productivity vary across developer profiles?
            - How does a simple classifier perform on the Q32 productivity response?
            """
        )
        st.caption(
            "These are analytical questions supported by the available questionnaire; "
            "they are not causal claims."
        )
    with right:
        st.subheader("Study snapshot")
        st.markdown(
            """
            <div class="surface">
            <b>Public analysis</b><br>
            Aggregated survey distributions with small categories suppressed.<br><br>
            <b>Best by macro F1</b><br>
            {} ({:.3f}) on a demonstration holdout.
            </div>
            """.format(
                best_name,
                best["macro_f1"],
            ),
            unsafe_allow_html=True,
        )

    st.subheader("Self-reported productivity distribution")
    counts = all_responses[Q_PRODUCTIVITY].dropna().value_counts()
    counts = counts[counts >= 5].rename_axis("Q32 response").reset_index(name="Records")
    figure = px.bar(
        counts,
        x="Q32 response",
        y="Records",
        title="Reported productivity categories (cells under five hidden)",
        color_discrete_sequence=["#60a5fa"],
    )
    render_chart(figure, height=320)
