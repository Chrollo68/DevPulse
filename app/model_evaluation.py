"""Model comparison page driven by saved Phase 2 results."""

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components import page_header, render_chart, research_notice
from app.data import MODEL_NAMES


DISPLAY_NAMES = {
    "dummy_most_frequent": "Dummy Classifier",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
}


def render(comparison, config, reports):
    page_header(
        "Model evaluation",
        "Compare saved experimental metrics and privacy-filtered class summaries.",
    )
    research_notice(
        "These results are an experimental demonstration, evaluated on a small "
        "holdout and not validated on a representative real-world sample. "
        "They should not be interpreted as predictive performance for developers.",
        warning=True,
    )
    best = comparison.sort_values("macro_f1", ascending=False).iloc[0]
    best_name = DISPLAY_NAMES.get(best["model"], best["model"])
    metrics = st.columns(4)
    metrics[0].metric("Evaluation records", "{:,}".format(config["test_rows"]))
    metrics[1].metric("Models compared", str(len(comparison)))
    metrics[2].metric("Target", "Q32")
    metrics[3].metric("Best macro F1", best_name, "{:.3f}".format(best["macro_f1"]))

    st.subheader("Held-out model comparison")
    display = comparison.copy()
    display["model"] = display["model"].map(DISPLAY_NAMES).fillna(display["model"])
    st.dataframe(
        display.rename(columns={"model": "Model"}).set_index("Model"),
        width="stretch",
    )
    metric_names = {
        "accuracy": "Accuracy",
        "macro_precision": "Macro precision",
        "macro_recall": "Macro recall",
        "macro_f1": "Macro F1",
    }
    chart_data = comparison.melt(
        id_vars="model",
        value_vars=list(metric_names),
        var_name="Metric",
        value_name="Score",
    )
    chart_data["model"] = chart_data["model"].map(DISPLAY_NAMES)
    chart_data["Metric"] = chart_data["Metric"].map(metric_names)
    figure = px.bar(
        chart_data,
        x="model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Model metrics on the same evaluation sample",
        color_discrete_sequence=["#60a5fa", "#a78bfa", "#22d3ee", "#34d399"],
        range_y=[0, 1],
    )
    render_chart(figure, height=390)
    st.caption(
        "Logistic Regression has the highest macro F1 in this saved experiment. "
        "Macro averages weight each class equally."
    )
    st.markdown(
        '<div class="surface"><b>Why not accuracy alone?</b><br>'
        '<span class="small-muted">The Q32 classes are imbalanced. A classifier '
        'that favors the most common category can achieve a deceptively useful-looking '
        'accuracy while failing to identify less common responses. Macro precision, '
        'recall, and F1 summarize each class equally, but remain noisy on this '
        'small evaluation sample.</span></div>',
        unsafe_allow_html=True,
    )

    model_key = st.selectbox(
        "Inspect model details",
        MODEL_NAMES,
        format_func=lambda value: DISPLAY_NAMES[value],
        key="evaluation_model",
    )
    report = reports[model_key]
    labels = report["labels"]
    matrix = report["confusion_matrix"]
    supports = [sum(row) for row in matrix]
    visible_indices = [
        index for index, support in enumerate(supports) if support >= 5
    ]
    visible_labels = [labels[index] for index in visible_indices]
    visible_matrix = [
        [
            matrix[row_index][column_index]
            if matrix[row_index][column_index] >= 5
            else None
            for column_index in visible_indices
        ]
        for row_index in visible_indices
    ]
    visible_text = [
        [
            str(matrix[row_index][column_index])
            if matrix[row_index][column_index] >= 5
            else "Suppressed"
            for column_index in visible_indices
        ]
        for row_index in visible_indices
    ]
    st.subheader("{}: confusion matrix".format(DISPLAY_NAMES[model_key]))
    st.caption(
        "Classes with fewer than five evaluation records and individual cells "
        "below five are omitted. Overall scores above use the complete saved report."
    )
    figure = go.Figure(
        data=go.Heatmap(
            z=visible_matrix,
            x=visible_labels,
            y=visible_labels,
            text=visible_text,
            texttemplate="%{text}",
            textfont={"color": "#f8fafc", "size": 13},
            colorscale=[[0, "#172238"], [0.5, "#5269cc"], [1, "#22d3ee"]],
            colorbar={"title": "Responses"},
            hovertemplate="Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>",
        )
    )
    figure.update_layout(
        title="Rows: actual Q32 · columns: predicted Q32",
        xaxis_title="Predicted category",
        yaxis_title="Actual category",
    )
    render_chart(figure, height=450)

    report_rows = []
    for label in labels:
        values = report["classification_report"][label]
        if values["support"] < 5:
            continue
        report_rows.append(
            {
                "Q32 category": label,
                "Precision": values["precision"],
                "Recall": values["recall"],
                "F1": values["f1-score"],
                "Support": int(values["support"]),
            }
        )
    st.subheader("Per-class report")
    st.dataframe(
        pd.DataFrame(report_rows).set_index("Q32 category"),
        width="stretch",
    )
    st.caption(
        "The report and confusion matrix are loaded from the saved evaluation JSON; "
        "the app does not retrain models or recompute scores."
    )
