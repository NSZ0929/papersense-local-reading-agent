from dataclasses import dataclass

from agent.memory_updater import MemoryUpdateResult, update_memory
from agent.models import (
    AssistanceDecision,
    Observation,
    ReaderMemory,
)
from agent.policy import decide_intervention
from agent.responder import generate_assistance


@dataclass
class AgentTurnResult:
    """One full cycle of the reading agent."""

    memory: ReaderMemory
    decision: AssistanceDecision
    assistance: str
    update_source: str
    warning: str = ""


def feedback_memory_update(
    previous_memory: ReaderMemory,
    observation: Observation,
) -> ReaderMemory:
    """Apply feedback without asking the LLM to reinterpret the whole paper."""

    data = previous_memory.model_dump()

    if observation.paper_title:
        data["paper_title"] = observation.paper_title

    if observation.paper_excerpt:
        data["current_excerpt"] = observation.paper_excerpt

    data["recent_observations"] = [
        *previous_memory.recent_observations,
        observation.text,
    ][-5:]

    data["turns_since_last_intervention"] = min(
        previous_memory.turns_since_last_intervention + 1,
        999,
    )

    if observation.feedback_kind == "helpful":
        data["confusion_level"] = max(
            0,
            previous_memory.confusion_level - 1,
        )
        data["feedback_summary"] = (
            "The reader marked the most recent assistance as helpful."
        )
        data["memory_summary"] = (
            f"The reader found recent support helpful while studying "
            f"{previous_memory.current_topic}."
        )

    elif observation.feedback_kind == "still_confused":
        data["confusion_level"] = 3

        if previous_memory.inferred_need == "none":
            data["inferred_need"] = "understand_concept"

        data["feedback_summary"] = (
            "The reader reported that the previous explanation was not sufficient."
        )
        data["memory_summary"] = (
            f"The reader is still confused about "
            f"{previous_memory.current_topic} and needs a clearer explanation."
        )

    elif observation.feedback_kind == "too_intrusive":
        data["interruption_preference"] = "minimal"
        data["turns_since_last_intervention"] = 0
        data["feedback_summary"] = (
            "The reader requested fewer unsolicited interruptions."
        )
        data["memory_summary"] = (
            "The reader prefers the assistant to intervene only when there is "
            "strong evidence of difficulty or an explicit request."
        )

    return ReaderMemory(**data)


def process_observation(
    previous_memory: ReaderMemory,
    observation: Observation,
) -> AgentTurnResult:
    """
    Complete agent pipeline:

    observation
    -> memory update
    -> policy decision
    -> optional assistance
    -> counter update
    """

    if observation.event_type == "help_feedback":
        updated_memory = feedback_memory_update(
            previous_memory,
            observation,
        )

        update_result = MemoryUpdateResult(
            memory=updated_memory,
            source="feedback-rule",
            warning="",
        )

    else:
        update_result = update_memory(
            previous_memory,
            observation,
        )

    updated_memory = update_result.memory

    decision = decide_intervention(
        updated_memory,
        observation,
    )

    if not decision.should_intervene:
        return AgentTurnResult(
            memory=updated_memory,
            decision=decision,
            assistance="",
            update_source=update_result.source,
            warning=update_result.warning,
        )

    assistance = generate_assistance(
        memory=updated_memory,
        observation=observation,
        decision=decision,
    )

    final_memory_data = updated_memory.model_dump()
    final_memory_data.update(
        {
            "turns_since_last_intervention": 0,
            "total_interventions": (
                updated_memory.total_interventions + 1
            ),
            "last_intervention_topic": updated_memory.current_topic,
        }
    )

    final_memory = ReaderMemory(**final_memory_data)

    return AgentTurnResult(
        memory=final_memory,
        decision=decision,
        assistance=assistance,
        update_source=update_result.source,
        warning=update_result.warning,
    )