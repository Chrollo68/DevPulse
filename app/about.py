"""Research context and methodology page."""

import streamlit as st

from app.components import page_header, research_notice
from src.data_loader import TARGET_COLUMN


def render():
    page_header(
        "About the research",
        "Research context, analytical approach, and limitations.",
    )
    st.subheader("Background and problem")
    st.markdown(
        """
        The project examines self-reported experiences with AI coding tools and
        agents, including use patterns, perceived productivity, code quality,
        trust, verification, and human oversight. The questionnaire records
        respondents' perceptions; it does not directly time or measure objective
        programming output.
        """
    )
    st.subheader("Objective and analytical questions")
    st.markdown(
        """
        The objective is to describe reported AI coding-agent adoption and
        productivity perceptions, explore differences across respondent groups,
        and demonstrate a bounded classification workflow for the Q32 response.

        - How do respondents report adopting and using AI coding tools and agents?
        - How do self-reported productivity responses differ across respondent characteristics?
        - How do baseline and conventional classifiers perform on the Q32 response?
        """
    )
    st.subheader("Questionnaire and data")
    st.markdown(
        """
        The questionnaire covers role, programming experience and skill,
        programming areas, AI tool adoption and frequency, productivity
        perceptions, code quality, trust, and review practices. Public charts
        present aggregate distributions only; individual records and free-text
        answers are not exposed.
        """
    )
    research_notice(
        "The research dataset is non-representative and includes records that "
        "do not correspond to verified participant observations. Counts refer "
        "to dataset records, not estimates of population prevalence.",
        warning=True,
    )
    st.subheader("Modeling methodology")
    st.markdown(
        """
        The experimental target is **{}**. The baseline is a most-frequent
        Dummy Classifier; Logistic Regression, Decision Tree, and Random Forest
        are compared on a stratified holdout (n=38). Preprocessing is inside
        each sklearn pipeline: most-frequent
        imputation and one-hot encoding for categorical features, median
        imputation and standard scaling for numeric features. Evaluation uses
        accuracy, macro precision, macro recall, macro F1, and confusion
        matrices. This is an experimental demonstration, not a model validated
        on a representative real-world sample.
        """.format(TARGET_COLUMN)
    )
    st.subheader("Limitations and interpretation")
    st.markdown(
        """
        - The dataset is not a representative sample of real developers.
        - Model results are based on a single 38-record holdout and are exploratory.
        - Some target categories have very small counts, making class-level scores unstable.
        - The survey is based on self-reported perceptions, not objective productivity measurements.
        - Relationships in survey charts are descriptive and do not demonstrate causation.
        - Other same-survey variables may still correlate with Q32; the predictor is an experiment, not a validated decision tool.
        """
    )
    st.subheader("Future scope")
    st.markdown(
        """
        Future research could collect a larger, ethically sourced sample of
        verified participants, predefine suitable predictors, assess models
        using a validation design appropriate to that sample, and measure
        programming outcomes directly. No such validation is claimed here.
        """
    )
