from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


ObservationType = Literal[
    "reading_progress",
    "repeated_reading",
    "explicit_question",
    "long_pause",
    "section_change",
    "help_feedback",
    "other",
]

FeedbackKind = Literal[
    "none",
    "helpful",
    "still_confused",
    "too_intrusive",
]

InferredNeed = Literal[
    "none",
    "understand_concept",
    "understand_method",
    "summarize_section",
    "check_understanding",
    "navigate_paper",
]

AssistanceAction = Literal[
    "stay_silent",
    "clarify_concept",
    "summarize_section",
    "ask_check_question",
    "offer_navigation",
]

InterruptionPreference = Literal[
    "normal",
    "reduced",
    "minimal",
]


class Observation(BaseModel):
    """One observable reader event."""

    model_config = ConfigDict(str_strip_whitespace=True)

    text: str = Field(
        min_length=1,
        max_length=1200,
        description="Natural-language description of reader behaviour.",
    )

    event_type: ObservationType = Field(
        default="other",
        description="Category of the observed reading behaviour.",
    )

    paper_title: str = Field(
        default="",
        max_length=250,
        description="Optional title of the paper currently being read.",
    )

    paper_excerpt: str = Field(
        default="",
        max_length=6000,
        description="Optional paragraph or page excerpt used as grounded context.",
    )

    feedback_kind: FeedbackKind = Field(
        default="none",
        description="Optional feedback about previous assistance.",
    )


class ReaderMemory(BaseModel):
    """Persistent state of the reader and the assistant's interaction history."""

    model_config = ConfigDict(str_strip_whitespace=True)

    reading_section: str = Field(default="Unknown", max_length=100)

    current_topic: str = Field(default="Unknown", max_length=200)

    inferred_need: InferredNeed = Field(default="none")

    confusion_level: int = Field(default=0, ge=0, le=3)

    confusing_concepts: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    memory_summary: str = Field(
        default="The reader has not provided enough observations yet.",
        max_length=600,
    )

    paper_title: str = Field(default="", max_length=250)

    current_excerpt: str = Field(default="", max_length=6000)

    interruption_preference: InterruptionPreference = Field(
        default="normal",
        description="How cautious the assistant should be with unsolicited help.",
    )

    feedback_summary: str = Field(
        default="No reader feedback has been recorded yet.",
        max_length=500,
    )

    turns_since_last_intervention: int = Field(default=99, ge=0)

    total_interventions: int = Field(default=0, ge=0)

    last_intervention_topic: str = Field(default="", max_length=200)

    recent_observations: list[str] = Field(
        default_factory=list,
        max_length=5,
    )


class CognitiveMemoryUpdate(BaseModel):
    """
    Fields the local LLM is allowed to update.

    Python keeps control of counters, paper context, preferences, and feedback.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    reading_section: str = Field(default="Unknown", max_length=100)

    current_topic: str = Field(default="Unknown", max_length=200)

    inferred_need: InferredNeed = Field(default="none")

    confusion_level: int = Field(default=0, ge=0, le=3)

    confusing_concepts: list[str] = Field(
        default_factory=list,
        max_length=5,
    )

    memory_summary: str = Field(
        default="The reader has not provided enough observations yet.",
        max_length=600,
    )


class AssistanceDecision(BaseModel):
    """Output of deterministic Python intervention policy."""

    should_intervene: bool

    action: AssistanceAction

    score: int = Field(ge=0, le=100)

    reasons: list[str] = Field(default_factory=list)