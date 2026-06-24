from agent.models import (
    AssistanceAction,
    AssistanceDecision,
    Observation,
    ReaderMemory,
)


COOLDOWN_BY_PREFERENCE = {
    "normal": 2,
    "reduced": 4,
    "minimal": 6,
}

THRESHOLD_BY_PREFERENCE = {
    "normal": 60,
    "reduced": 70,
    "minimal": 85,
}


def choose_action(memory: ReaderMemory) -> AssistanceAction:
    """Map inferred reader need to one concrete support action."""

    if memory.inferred_need in {
        "understand_concept",
        "understand_method",
    }:
        return "clarify_concept"

    if memory.inferred_need == "summarize_section":
        return "summarize_section"

    if memory.inferred_need == "check_understanding":
        return "ask_check_question"

    if memory.inferred_need == "navigate_paper":
        return "offer_navigation"

    return "offer_navigation"


def decide_intervention(
    memory: ReaderMemory,
    observation: Observation,
) -> AssistanceDecision:
    """
    Decide whether the assistant should interrupt the reader.

    LLM interprets semantic state.
    Python makes stable and explainable intervention decisions.
    """

    reasons: list[str] = []
    score = 0

    if observation.event_type == "explicit_question":
        return AssistanceDecision(
            should_intervene=True,
            action=choose_action(memory),
            score=100,
            reasons=[
                "The reader explicitly asked for help.",
                f"Detected confusion level: {memory.confusion_level}/3.",
            ],
        )

    if observation.event_type == "help_feedback":
        if observation.feedback_kind == "still_confused":
            return AssistanceDecision(
                should_intervene=True,
                action="clarify_concept",
                score=95,
                reasons=[
                    "The reader reported that the previous explanation was not sufficient.",
                    "The assistant should provide a clearer follow-up explanation.",
                ],
            )

        if observation.feedback_kind == "helpful":
            return AssistanceDecision(
                should_intervene=False,
                action="stay_silent",
                score=0,
                reasons=[
                    "The reader marked the previous assistance as helpful.",
                    "No additional interruption is needed now.",
                ],
            )

        if observation.feedback_kind == "too_intrusive":
            return AssistanceDecision(
                should_intervene=False,
                action="stay_silent",
                score=0,
                reasons=[
                    "The reader requested fewer unsolicited interruptions.",
                    "The future cooldown has been increased.",
                ],
            )

    cooldown = COOLDOWN_BY_PREFERENCE[memory.interruption_preference]

    if memory.turns_since_last_intervention < cooldown:
        return AssistanceDecision(
            should_intervene=False,
            action="stay_silent",
            score=0,
            reasons=[
                f"Cooldown active: preference requires {cooldown} turns before another unsolicited message.",
                "No explicit question overrides the cooldown.",
            ],
        )

    if memory.confusion_level == 3:
        score += 70
        reasons.append("Strong evidence of confusion was detected.")

    elif memory.confusion_level == 2:
        score += 35
        reasons.append("Clear but not extreme confusion was detected.")

    elif memory.confusion_level == 1:
        score += 10
        reasons.append("Mild uncertainty was detected.")

    if observation.event_type == "repeated_reading":
        score += 25
        reasons.append("The reader is repeatedly reading the same material.")

    if observation.event_type == "long_pause":
        if memory.confusion_level >= 2:
            score += 20
            reasons.append(
                "A long pause occurred while the reader appears confused."
            )
        else:
            reasons.append(
                "A long pause alone is weak evidence and does not justify interruption."
            )

    if (
        observation.event_type == "section_change"
        and memory.confusion_level <= 1
        and memory.turns_since_last_intervention >= 6
    ):
        score += 60
        reasons.append(
            "The reader changed section after a sustained reading period."
        )

    threshold = THRESHOLD_BY_PREFERENCE[memory.interruption_preference]
    should_intervene = score >= threshold

    if should_intervene:
        return AssistanceDecision(
            should_intervene=True,
            action=choose_action(memory),
            score=min(score, 100),
            reasons=reasons,
        )

    if not reasons:
        reasons.append(
            "No strong evidence suggests that an interruption would be useful."
        )

    reasons.append(
        f"Priority score {min(score, 100)}/100 is below the intervention threshold of {threshold}/100."
    )

    return AssistanceDecision(
        should_intervene=False,
        action="stay_silent",
        score=min(score, 100),
        reasons=reasons,
    )