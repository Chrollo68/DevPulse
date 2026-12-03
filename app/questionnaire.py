"""Interactive research questionnaire matching the study Google Form."""

import streamlit as st

from app.components import page_header, research_notice
from src.survey_storage import (
    ALL_QUESTION_SPECS,
    SURVEY_MODULES,
    save_questionnaire_response,
    validate_questionnaire_submission,
)


SURVEYCIRCLE_CODE = "99S2-HYAS-3F4X-5TMT"
RECEIPT_STATE_KEY = "questionnaire_submission_receipt"


def _render_question_widget(spec, question_index):
    """Render one survey widget and return its current value."""
    key = "questionnaire_q_{}".format(question_index)

    if spec.kind == "single":
        return st.selectbox(
            spec.column,
            options=list(spec.options),
            index=None,
            placeholder="Select an option...",
            key=key,
        )

    if spec.kind == "multi":
        return st.multiselect(
            spec.column,
            options=list(spec.options),
            default=[],
            placeholder="Select one or more options...",
            key=key,
        )

    if spec.kind == "scale":
        options = list(range(spec.min_value, spec.max_value + 1))
        help_text = "{} ({}) to {} ({})".format(
            spec.min_value,
            spec.min_label,
            spec.max_value,
            spec.max_label,
        )
        return st.radio(
            spec.column,
            options=options,
            index=None,
            horizontal=True,
            key=key,
            help=help_text,
            captions=None,
        )

    if spec.kind == "text":
        return st.text_area(
            spec.column,
            value="",
            height=96,
            placeholder="Write your response here...",
            key=key,
        )

    raise ValueError("Unsupported question kind: {}".format(spec.kind))


def _clear_form_state():
    """Reset questionnaire widget values in session state after submission."""
    for index in range(len(ALL_QUESTION_SPECS)):
        key = "questionnaire_q_{}".format(index)
        if key in st.session_state:
            del st.session_state[key]


def render():
    """Render the full 5-module questionnaire and persist submitted responses."""
    page_header(
        "Survey questionnaire",
        "Complete the 5-module research questionnaire on AI coding agents. "
        "Your response is validated and saved directly to the study storage.",
    )
    research_notice(
        "This study examines how AI coding agents affect developer productivity, "
        "code quality, reliability, learning, trust, and software development "
        "effectiveness. Estimated completion time: 5–8 minutes. Public charts "
        "only report aggregated counts for categories with at least five records; "
        "free-text answers are never shown publicly."
    )

    receipt = st.session_state.pop(RECEIPT_STATE_KEY, None)
    if receipt:
        st.success(
            "Thank you for participating! Your response was recorded at {} "
            "(total research records: {:,}).".format(
                receipt["timestamp"],
                receipt["total_records"],
            )
        )
        st.markdown(
            '<div class="surface"><b>SurveyCircle Participation Code</b><br>'
            '<span class="small-muted">If you found this survey via SurveyCircle, '
            'enter this code after submitting: <code>{}</code></span></div>'.format(
                SURVEYCIRCLE_CODE
            ),
            unsafe_allow_html=True,
        )

    with st.form("research_questionnaire_form", clear_on_submit=False):
        st.caption("All 38 questions across the 5 modules are required.")
        responses_payload = {}
        question_index = 0

        for module_index, module in enumerate(SURVEY_MODULES):
            with st.expander(
                module.title,
                expanded=True,
            ):
                st.caption(module.description)
                if module_index in (2, 3):
                    columns = st.columns(2)
                    for offset, spec in enumerate(module.questions):
                        with columns[offset % 2]:
                            responses_payload[spec.column] = _render_question_widget(
                                spec, question_index
                            )
                        question_index += 1
                else:
                    for spec in module.questions:
                        responses_payload[spec.column] = _render_question_widget(
                            spec, question_index
                        )
                        if spec.kind == "scale":
                            st.caption(
                                "{} = {} · {} = {}".format(
                                    spec.min_value,
                                    spec.min_label,
                                    spec.max_value,
                                    spec.max_label,
                                )
                            )
                        question_index += 1

        submitted = st.form_submit_button(
            "Submit questionnaire response",
            width="stretch",
        )

    if not submitted:
        return

    _, errors = validate_questionnaire_submission(responses_payload)
    if errors:
        preview = "\n".join("- {}".format(item) for item in errors[:6])
        remaining = len(errors) - 6
        if remaining > 0:
            preview += "\n- ...and {} more unanswered question(s).".format(remaining)
        st.error(
            "Please complete all required questions before submitting:\n{}".format(
                preview
            )
        )
        return

    try:
        receipt = save_questionnaire_response(responses_payload)
    except (OSError, ValueError) as exc:
        st.error("Could not save your questionnaire response: {}".format(exc))
        return

    _clear_form_state()
    st.session_state[RECEIPT_STATE_KEY] = receipt
    st.rerun()

