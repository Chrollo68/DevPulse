"""Interactive, explicitly experimental prediction using the saved pipeline."""

import re

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import (
    MIN_PUBLIC_CELL_SIZE,
    page_header,
    pretty_value,
    question_number,
    render_chart,
    research_notice,
)
from src.data_loader import TARGET_COLUMN


GROUPS = [
    ("Developer profile and adoption (Q1-Q11)", range(1, 12)),
    ("Attitudes and safeguards (Q16-Q30)", range(16, 31)),
    ("Trust and additional factors (Q34-Q38)", range(34, 39)),
]


def _widget_label(column):
    question = question_number(column)
    text = re.sub(r"^\d+\.\s*", "", column)
    return "Q{} · {}".format(question, text) if question is not None else text


def _add_input(column, training_data, column_index):
    key = "prediction_feature_{}".format(column_index)
    if question_number(column) in {37, 38}:
        return st.text_input(
            _widget_label(column),
            value="",
            placeholder="Optional hypothetical text",
            key=key,
            help="Stored free-text answers are not shown; unobserved values are handled by the saved pipeline.",
        )

    series = training_data[column]
    if pd.api.types.is_numeric_dtype(series):
        values = pd.to_numeric(series, errors="coerce").dropna()
        if values.empty:
            raise ValueError("No training values are available for {}.".format(column))
        minimum = float(values.min())
        maximum = float(values.max())
        default = float(values.mode().iloc[0])
        is_integer = pd.api.types.is_integer_dtype(series)
        if is_integer:
            return st.number_input(
                _widget_label(column),
                min_value=int(minimum),
                max_value=int(maximum),
                value=int(default),
                step=1,
                key=key,
            )
        return st.number_input(
            _widget_label(column),
            min_value=minimum,
            max_value=maximum,
            value=default,
            key=key,
        )

    counts = series.dropna().astype(str).value_counts()
    options = counts[counts >= MIN_PUBLIC_CELL_SIZE].index.tolist()
    if not options:
        return st.text_input(
            _widget_label(column),
            value="",
            placeholder="Enter a hypothetical value",
            key=key,
        )
    return st.selectbox(
        _widget_label(column),
        options,
        index=0,
        format_func=pretty_value,
        key=key,
        help=(
            "Categories with fewer than five training records are not shown. "
            "The saved encoder handles unobserved categories."
        ),
    )


def render(feature_reference, model_artifact):
    page_header(
        "Productivity predictor",
        "Explore what the saved Logistic Regression pipeline predicts for a "
        "hypothetical profile using its exact trained feature schema.",
    )
    research_notice(
        "Experimental demonstration only: this saved model has not been "
        "validated on a representative real-world sample and does not measure "
        "a person's actual productivity. Class scores are model probabilities, "
        "not calibrated or real-world confidence.",
        warning=True,
    )

    model = model_artifact["model"]
    feature_columns = model_artifact["feature_columns"]
    if any(column not in feature_reference.columns for column in feature_columns):
        raise ValueError("The saved model artifact does not match its feature reference.")
    if len(feature_columns) != 31:
        raise ValueError(
            "Expected the verified 31-feature Phase 2 schema, found {}.".format(
                len(feature_columns)
            )
        )
    st.caption(
        "Saved Logistic Regression artifact · {} required features · no retraining"
        .format(len(feature_columns))
    )

    with st.form("q32_prediction_form"):
        st.markdown("#### Hypothetical respondent profile")
        st.caption(
            "Complete all 31 inputs. No respondent-level answers are shown, "
            "and the saved model is not retrained."
        )
        form_values = {}
        for group_title, question_range in GROUPS:
            group_columns = [
                (index, column)
                for index, column in enumerate(feature_columns)
                if question_number(column) in question_range
            ]
            if not group_columns:
                continue
            with st.expander(group_title, expanded=group_title.startswith("Developer")):
                widget_columns = st.columns(2)
                for index, (feature_index, column) in enumerate(group_columns):
                    with widget_columns[index % 2]:
                        form_values[column] = _add_input(
                            column, feature_reference, feature_index
                        )
        submitted = st.form_submit_button(
            "Generate experimental prediction",
            width="stretch",
        )

    if not submitted:
        return
    missing = [column for column in feature_columns if column not in form_values]
    if missing:
        raise ValueError("The prediction form is missing features: {}".format(missing))

    input_frame = pd.DataFrame(
        [{column: form_values[column] for column in feature_columns}],
        columns=feature_columns,
    )
    predicted = model.predict(input_frame)[0]
    probabilities = model.predict_proba(input_frame)[0]
    classes = list(model.classes_)
    scores = pd.DataFrame(
        {"Q32 category": classes, "Model probability": probabilities}
    ).sort_values("Model probability", ascending=True)

    st.markdown("---")
    st.markdown("#### Experimental model output")
    st.metric("Predicted Q32 category", str(predicted))
    figure = px.bar(
        scores,
        x="Model probability",
        y="Q32 category",
        orientation="h",
        range_x=[0, 1],
        title="Saved model class probabilities",
        color="Model probability",
        color_continuous_scale=["#5269cc", "#a78bfa", "#22d3ee"],
    )
    render_chart(figure, height=330)
    st.caption(
        "This is a hypothetical classification output from the saved model. "
        "It should not be interpreted as a person's measured productivity or "
        "as a validated real-world prediction."
    )
