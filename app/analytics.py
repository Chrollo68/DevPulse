"""Interactive descriptive analytics for the survey responses."""

import streamlit as st

from app.components import (
    apply_characteristic_filters,
    count_bar,
    multi_choice_bar,
    page_header,
    research_notice,
)


QUESTIONS = {
    "role": "1. What is your current role?",
    "experience": "2. How many years of programming experience do you have?",
    "areas": "3. Which programming areas do you have experience with?",
    "skill": "4. How would you rate your overall programming skill?",
    "adoption": "6. Have you used AI tools for programming?",
    "tools": "7. Which AI coding tools have you used?",
    "frequency": "8. How frequently do you use AI for programming?",
    "agent_frequency": "9. How frequently do you use AI agents capable of performing multiple coding tasks autonomously?",
    "purpose": "10. What do you mainly use AI coding tools for?",
    "assisted_work": "11. How much of your programming work is currently assisted by AI?",
    "reliability": "16. AI-generated code generally meets my functional requirements.",
    "verify": "21. I verify AI-generated code before integrating it into my project.",
    "human_review": "30. Human review is necessary when using AI coding agents.",
    "productivity": "32. Compared with coding without AI, how would you rate your productivity when using AI coding agents?",
    "quality": "33. Compared with manually written code, how would you rate the quality of AI-assisted code?",
    "small_trust": "34. How much would you trust an AI coding agent to independently implement a small software feature?",
    "complete_trust": "35. How much would you trust an AI coding agent to independently implement a complete software feature?",
}


def render(all_responses):
    page_header(
        "Survey analytics",
        "Explore aggregated distributions of AI tool adoption, usage, and "
        "self-reported perceptions.",
    )
    research_notice(
        "Counts refer to records in a non-representative research dataset, not "
        "verified participant totals. Categories with fewer than five records "
        "are suppressed; descriptive patterns do not establish causation."
    )
    data = all_responses.copy()
    data = apply_characteristic_filters(data, "analytics")
    if data.empty:
        st.warning("No responses match the selected filters.")
        return
    if len(data) < 5:
        st.info("This filter is too narrow to display; at least five records are required.")
        return
    st.caption("Records included after filters: {:,}.".format(len(data)))

    st.subheader("Developer profile")
    left, right = st.columns(2)
    with left:
        count_bar(data, QUESTIONS["role"], "Developer role")
    with right:
        count_bar(data, QUESTIONS["experience"], "Programming experience")
    left, right = st.columns(2)
    with left:
        count_bar(data, QUESTIONS["skill"], "Self-rated programming skill")
    with right:
        multi_choice_bar(
            data,
            QUESTIONS["areas"],
            "Programming area",
            "Programming areas (individual selections; top 12)",
        )

    st.subheader("AI coding adoption and usage")
    left, right = st.columns(2)
    with left:
        count_bar(data, QUESTIONS["adoption"], "Used AI coding tools")
    with right:
        multi_choice_bar(
            data,
            QUESTIONS["tools"],
            "AI coding tool",
            "AI coding tools (individual selections; top 12)",
        )
    left, right = st.columns(2)
    with left:
        count_bar(data, QUESTIONS["frequency"], "AI programming usage frequency")
    with right:
        count_bar(
            data,
            QUESTIONS["agent_frequency"],
            "Autonomous-agent usage frequency",
        )
    left, right = st.columns(2)
    with left:
        count_bar(
            data,
            QUESTIONS["assisted_work"],
            "Programming work assisted by AI",
        )
    with right:
        count_bar(
            data,
            QUESTIONS["purpose"],
            "Main stated use (top 12 exact responses)",
            top_n=12,
        )

    st.subheader("Perceived outcomes and safeguards")
    left, right = st.columns(2)
    with left:
        count_bar(data, QUESTIONS["productivity"], "Self-reported productivity")
    with right:
        count_bar(data, QUESTIONS["quality"], "Perceived AI-assisted code quality")
    left, right = st.columns(2)
    with left:
        count_bar(data, QUESTIONS["reliability"], "Functional reliability perception")
    with right:
        count_bar(data, QUESTIONS["verify"], "Verification before integration")
    left, right = st.columns(2)
    with left:
        count_bar(data, QUESTIONS["small_trust"], "Trust: small feature")
    with right:
        count_bar(data, QUESTIONS["complete_trust"], "Trust: complete feature")
    count_bar(data, QUESTIONS["human_review"], "Need for human review")
    st.caption(
        "Counts are response frequencies, not objective measures of developer "
        "productivity. Multi-select questions are split into individual choices."
    )
