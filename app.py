"""Streamlit entry point for AI Productivity Intelligence."""

import streamlit as st

from app import (
    about,
    analytics,
    dataset_explorer,
    developer_insights,
    model_evaluation,
    overview,
    predictor,
    questionnaire,
)
from app.data import (
    MODEL_DIR,
    load_logistic_artifact,
    load_phase2_outputs,
    load_responses,
)
from app.styles import apply_styles


st.set_page_config(
    page_title="AI Productivity Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="collapsed",
)
apply_styles()

PAGES = [
    "Research overview",
    "Survey analytics",
    "Developer insights",
    "Productivity predictor",
    "Model evaluation",
    "Aggregate data explorer",
    "Survey questionnaire",
    "Methodology & limitations",
]

st.markdown(
    """
    <div class="top-brand-bar">
      <div>
        <div class="eyebrow">MSc IT · research</div>
        <div class="top-brand-title">AI Productivity Intelligence</div>
      </div>
      <div class="top-brand-badge">Interactive survey analytics &amp; experimental ML</div>
    </div>
    """,
    unsafe_allow_html=True,
)


try:
    survey_records, feature_reference = load_responses()
    comparison, experiment_config, evaluation_reports = load_phase2_outputs()

except Exception as exc:
    st.error("DevPulse artifact loading failed.")

    st.write("Error type:", type(exc).__name__)
    st.write("Error details:", str(exc))

    with st.expander("Technical traceback", expanded=True):
        st.exception(exc)

    st.stop()

tabs = st.tabs(
    PAGES,
    key="main_navigation",
    on_change="rerun",
    bind="query-params",
)

with tabs[0]:
    overview.render(survey_records, comparison)

with tabs[1]:
    analytics.render(survey_records)

with tabs[2]:
    developer_insights.render(survey_records)

with tabs[3]:
    model_path = MODEL_DIR / "logistic_regression.joblib"
    try:
        artifact = load_logistic_artifact(
            str(model_path), model_path.stat().st_mtime_ns
        )
        predictor.render(feature_reference, artifact)
    except (FileNotFoundError, ValueError, OSError, UnicodeError):
        st.error("The saved prediction model could not be loaded or validated.")

with tabs[4]:
    model_evaluation.render(comparison, experiment_config, evaluation_reports)

with tabs[5]:
    dataset_explorer.render(survey_records)

with tabs[6]:
    questionnaire.render()

with tabs[7]:
    about.render()
