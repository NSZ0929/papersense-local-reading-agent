import io
from datetime import datetime
from pathlib import Path

import streamlit as st
from pypdf import PdfReader

from agent.engine import AgentTurnResult, process_observation
from agent.models import Observation, ReaderMemory
from agent.storage import (
    append_interaction_log,
    clear_persisted_data,
    export_session_json,
    load_session_state,
    save_session_state,
)


st.set_page_config(
    page_title="PaperSense",
    page_icon="📄",
    layout="wide",
)


EVENT_TYPES = {
    "Reading progress": "reading_progress",
    "Repeated reading": "repeated_reading",
    "Explicit question": "explicit_question",
    "Long pause": "long_pause",
    "Section change": "section_change",
    "Help feedback": "help_feedback",
    "Other": "other",
}


DEMO_TITLE = "Demo Paper: Contrastive Representation Learning"

DEMO_EXCERPT = (
    "Our method trains an encoder using contrastive loss. "
    "Two augmented views of the same input form a positive pair, while "
    "representations from different inputs form negative pairs. "
    "The objective encourages positive pairs to have similar embeddings "
    "and negative pairs to be separated in the representation space."
)


DEMO_SCENARIOS = {
    "Explicit question": {
        "event_type": "explicit_question",
        "text": (
            "The user asks: I do not understand how contrastive loss works "
            "in the Method section."
        ),
        "paper_title": DEMO_TITLE,
        "paper_excerpt": DEMO_EXCERPT,
    },
    "Repeated difficulty": {
        "event_type": "repeated_reading",
        "text": (
            "The user rereads the Method section several times and pauses "
            "at the explanation of contrastive loss."
        ),
        "paper_title": DEMO_TITLE,
        "paper_excerpt": DEMO_EXCERPT,
    },
    "Normal reading": {
        "event_type": "reading_progress",
        "text": (
            "The user continues reading the Introduction section about "
            "representation learning."
        ),
        "paper_title": DEMO_TITLE,
        "paper_excerpt": (
            "Representation learning transforms raw inputs into embeddings "
            "that preserve meaningful similarities and differences."
        ),
    },
    "Long pause": {
        "event_type": "long_pause",
        "text": (
            "The user has paused for two minutes while reading a paragraph "
            "about self-attention in the Method section."
        ),
        "paper_title": "Demo Paper: Attention-Based Models",
        "paper_excerpt": (
            "Self-attention computes a weighted combination of token "
            "representations. The weight assigned to each token depends on "
            "its relevance to the current token."
        ),
    },
    "Section change": {
        "event_type": "section_change",
        "text": (
            "The user has finished reading the Introduction and moved to "
            "the Method section."
        ),
        "paper_title": DEMO_TITLE,
        "paper_excerpt": DEMO_EXCERPT,
    },
}


@st.cache_data(show_spinner=False)
def extract_pdf_pages(pdf_bytes: bytes) -> list[str]:
    """Extract text from every PDF page for optional context grounding."""

    reader = PdfReader(io.BytesIO(pdf_bytes))
    pages: list[str] = []

    for page in reader.pages:
        pages.append((page.extract_text() or "").strip())

    return pages


def initialise_session_state() -> None:
    """Load saved memory once for the current Streamlit browser session."""

    if "memory" not in st.session_state:
        memory, history = load_session_state()

        st.session_state.memory = memory
        st.session_state.history = history
        st.session_state.last_result = None

    if "event_type_widget" not in st.session_state:
        st.session_state.event_type_widget = "Reading progress"

    if "observation_text_widget" not in st.session_state:
        st.session_state.observation_text_widget = ""

    if "paper_title_widget" not in st.session_state:
        st.session_state.paper_title_widget = ""

    if "paper_excerpt_widget" not in st.session_state:
        st.session_state.paper_excerpt_widget = ""


def reset_current_session() -> None:
    """Reset current in-memory state but keep audit logs."""

    st.session_state.memory = ReaderMemory()
    st.session_state.history = []
    st.session_state.last_result = None
    st.session_state.event_type_widget = "Reading progress"
    st.session_state.observation_text_widget = ""
    st.session_state.paper_title_widget = ""
    st.session_state.paper_excerpt_widget = ""

    save_session_state(
        st.session_state.memory,
        st.session_state.history,
    )


def restore_normal_preference() -> None:
    """Restore normal unsolicited-intervention behaviour."""

    data = st.session_state.memory.model_dump()
    data["interruption_preference"] = "normal"
    data["feedback_summary"] = (
        "The reader restored the default intervention preference."
    )

    st.session_state.memory = ReaderMemory(**data)

    save_session_state(
        st.session_state.memory,
        st.session_state.history,
    )


def run_turn(observation: Observation) -> AgentTurnResult:
    """Run one complete agent cycle and persist it."""

    result = process_observation(
        st.session_state.memory,
        observation,
    )

    st.session_state.memory = result.memory
    st.session_state.last_result = result

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "observation": observation.model_dump(mode="json"),
        "memory": result.memory.model_dump(mode="json"),
        "decision": result.decision.model_dump(mode="json"),
        "assistance": result.assistance,
        "update_source": result.update_source,
        "warning": result.warning,
    }

    st.session_state.history.append(record)
    st.session_state.history = st.session_state.history[-100:]

    append_interaction_log(record)

    save_session_state(
        st.session_state.memory,
        st.session_state.history,
    )

    return result


def set_demo_inputs(scenario: dict) -> None:
    """Fill normal widgets before they are created."""

    event_label = next(
        label
        for label, value in EVENT_TYPES.items()
        if value == scenario["event_type"]
    )

    st.session_state.event_type_widget = event_label
    st.session_state.observation_text_widget = scenario["text"]
    st.session_state.paper_title_widget = scenario["paper_title"]
    st.session_state.paper_excerpt_widget = scenario["paper_excerpt"]


def display_memory(memory: ReaderMemory) -> None:
    """Display reader memory clearly without truncating fields."""

    left, right = st.columns(2)

    with left:
        st.markdown("**Current section**")
        st.subheader(memory.reading_section)

        st.markdown("**Current topic**")
        st.subheader(memory.current_topic)

        st.metric("Confusion level", f"{memory.confusion_level} / 3")

    with right:
        st.markdown("**Inferred need**")
        st.subheader(memory.inferred_need.replace("_", " "))

        st.metric("Interventions", memory.total_interventions)

        st.metric(
            "Turns since last intervention",
            memory.turns_since_last_intervention,
        )

    st.markdown("**Interruption preference**")
    st.write(memory.interruption_preference)

    st.markdown("**Potentially confusing concepts**")
    concepts = ", ".join(memory.confusing_concepts)
    st.write(concepts if concepts else "None detected yet.")

    st.markdown("**Memory summary**")
    st.info(memory.memory_summary)

    st.markdown("**Feedback summary**")
    st.caption(memory.feedback_summary)

    st.markdown("**Paper context currently retained**")

    if memory.paper_title:
        st.write(f"**Title:** {memory.paper_title}")
    else:
        st.write("No paper title has been supplied.")

    if memory.current_excerpt:
        with st.expander("Show current excerpt used for grounding"):
            st.write(memory.current_excerpt)
    else:
        st.caption("No paper excerpt has been supplied yet.")


def display_decision(result: AgentTurnResult) -> None:
    """Display policy decision and internal reliability information."""

    decision = result.decision

    if decision.should_intervene:
        st.success(
            f"Intervention approved · Action: `{decision.action}` "
            f"· Priority score: {decision.score}/100"
        )
    else:
        st.info(
            f"Agent stays silent · Priority score: {decision.score}/100"
        )

    st.markdown("**Decision reasons**")

    for reason in decision.reasons:
        st.write(f"- {reason}")

    st.caption(f"Memory update source: `{result.update_source}`")

    if result.warning:
        st.warning(result.warning)


initialise_session_state()

demo_to_run: str | None = None
pdf_context_to_apply: tuple[str, str] | None = None

with st.sidebar:
    st.header("Controls")

    if st.button("Reset current session", use_container_width=True):
        reset_current_session()
        st.rerun()

    if st.button("Restore normal interruption preference", use_container_width=True):
        restore_normal_preference()
        st.rerun()

    st.divider()

    st.subheader("One-click demos")
    st.caption("Each button automatically runs a complete Agent turn.")

    for demo_name in DEMO_SCENARIOS:
        if st.button(
            f"▶ Run demo: {demo_name}",
            use_container_width=True,
            key=f"demo_{demo_name}",
        ):
            demo_to_run = demo_name

    st.divider()

    st.subheader("Optional PDF context")

    uploaded_pdf = st.file_uploader(
        "Upload a paper PDF",
        type=["pdf"],
    )

    if uploaded_pdf is not None:
        try:
            pages = extract_pdf_pages(uploaded_pdf.getvalue())

            if pages:
                selected_page = st.selectbox(
                    "Choose one page as context",
                    options=list(range(len(pages))),
                    format_func=lambda page: f"Page {page + 1}",
                )

                page_text = pages[selected_page][:6000]

                if page_text:
                    st.caption(
                        f"Extracted {len(page_text)} characters from page "
                        f"{selected_page + 1}."
                    )

                    if st.button(
                        "Use selected PDF page as context",
                        use_container_width=True,
                    ):
                        title = Path(uploaded_pdf.name).stem
                        pdf_context_to_apply = (title, page_text)

                else:
                    st.warning(
                        "No extractable text was found on this page. "
                        "Try another page or paste the paragraph manually."
                    )

        except Exception as error:
            st.error(f"Could not read this PDF: {type(error).__name__}")

    st.divider()

    st.download_button(
        "Download current session JSON",
        data=export_session_json(
            st.session_state.memory,
            st.session_state.history,
        ),
        file_name="papersense_session.json",
        mime="application/json",
        use_container_width=True,
    )

    if st.button("Delete saved logs and memory", use_container_width=True):
        clear_persisted_data()
        reset_current_session()
        st.rerun()

    st.divider()

    st.caption(
        "Ollama must remain running locally while PaperSense is open."
    )


if pdf_context_to_apply:
    title, excerpt = pdf_context_to_apply
    st.session_state.paper_title_widget = title
    st.session_state.paper_excerpt_widget = excerpt


if demo_to_run:
    set_demo_inputs(DEMO_SCENARIOS[demo_to_run])


st.title("PaperSense")
st.caption(
    "A non-intrusive local AI assistant for scientific-paper reading. "
    "Powered by DeepSeek R1 through Ollama."
)

input_column, memory_column = st.columns([1.05, 0.95])

with input_column:
    st.subheader("1. Add a reader observation")

    event_label = st.selectbox(
        "Observation type",
        options=list(EVENT_TYPES.keys()),
        key="event_type_widget",
    )

    observation_text = st.text_area(
        "What happened while the reader was reading?",
        height=150,
        key="observation_text_widget",
        placeholder=(
            "Example: The user rereads the Method section three times "
            "and asks how contrastive loss works."
        ),
    )

    with st.expander("Paper context", expanded=True):
        paper_title = st.text_input(
            "Paper title",
            key="paper_title_widget",
        )

        paper_excerpt = st.text_area(
            "Current paragraph or excerpt",
            height=200,
            max_chars=6000,
            key="paper_excerpt_widget",
            placeholder=(
                "Paste one relevant paragraph or use the PDF tool in the sidebar."
            ),
        )

        st.caption(
            "Recommended context size: about 50–400 words. "
            "Short, relevant excerpts produce more reliable explanations."
        )

    process_clicked = st.button(
        "Process observation",
        type="primary",
        use_container_width=True,
    )

    should_run = process_clicked or demo_to_run is not None

    if should_run:
        if not observation_text.strip():
            st.warning("Please describe one reader observation first.")
        else:
            observation = Observation(
                text=observation_text,
                event_type=EVENT_TYPES[event_label],
                paper_title=paper_title,
                paper_excerpt=paper_excerpt,
            )

            with st.spinner(
                "Updating memory, evaluating intervention, and generating help..."
            ):
                run_turn(observation)

            st.rerun()

with memory_column:
    st.subheader("2. Current reader memory")
    display_memory(st.session_state.memory)

st.divider()

st.subheader("3. Agent decision")

result = st.session_state.last_result

if result is None:
    st.info(
        "No observation has been processed yet. "
        "Use a one-click demo or enter your own reading observation."
    )

else:
    display_decision(result)

    if result.assistance:
        st.subheader("4. Reader-facing assistance")
        st.success(result.assistance)

        st.markdown("**Was this assistance useful?**")

        feedback_columns = st.columns(3)

        helpful_clicked = feedback_columns[0].button(
            "Helpful",
            use_container_width=True,
            key=f"helpful_{len(st.session_state.history)}",
        )

        confused_clicked = feedback_columns[1].button(
            "Still confused",
            use_container_width=True,
            key=f"confused_{len(st.session_state.history)}",
        )

        intrusive_clicked = feedback_columns[2].button(
            "Too intrusive",
            use_container_width=True,
            key=f"intrusive_{len(st.session_state.history)}",
        )

        feedback_kind = "none"
        feedback_text = ""

        if helpful_clicked:
            feedback_kind = "helpful"
            feedback_text = (
                "The reader marked the previous assistance as helpful."
            )

        elif confused_clicked:
            feedback_kind = "still_confused"
            feedback_text = (
                "The reader says they are still confused and need a clearer explanation."
            )

        elif intrusive_clicked:
            feedback_kind = "too_intrusive"
            feedback_text = (
                "The reader says the previous intervention was too intrusive."
            )

        if feedback_kind != "none":
            feedback_observation = Observation(
                text=feedback_text,
                event_type="help_feedback",
                paper_title=st.session_state.memory.paper_title,
                paper_excerpt=st.session_state.memory.current_excerpt,
                feedback_kind=feedback_kind,
            )

            with st.spinner("Updating reader feedback preferences..."):
                run_turn(feedback_observation)

            st.rerun()

    else:
        st.caption(
            "No reader-facing message was generated because the policy "
            "decided that interruption would not be useful."
        )

st.divider()

st.subheader("Interaction history")

if not st.session_state.history:
    st.caption("No interactions in this session yet.")

else:
    for index, record in enumerate(
        reversed(st.session_state.history),
        start=1,
    ):
        interaction_number = len(st.session_state.history) - index + 1

        with st.expander(
            f"Interaction {interaction_number}: "
            f"{record['observation']['event_type']}"
        ):
            st.markdown("**Observation**")
            st.write(record["observation"]["text"])

            if record["observation"].get("paper_title"):
                st.markdown("**Paper title**")
                st.write(record["observation"]["paper_title"])

            if record["observation"].get("paper_excerpt"):
                st.markdown("**Paper context**")
                st.write(record["observation"]["paper_excerpt"])

            st.markdown("**Decision**")
            st.json(record["decision"])

            if record.get("assistance"):
                st.markdown("**Assistance**")
                st.write(record["assistance"])

            st.markdown("**Memory after this turn**")
            st.json(record["memory"])

            st.caption(
                f"Memory update source: {record.get('update_source', 'unknown')}"
            )

            if record.get("warning"):
                st.warning(record["warning"])