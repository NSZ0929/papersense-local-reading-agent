import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from ollama import Client

from agent.models import CognitiveMemoryUpdate, Observation, ReaderMemory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL = os.getenv("OLLAMA_MODEL")

if not MODEL:
    raise RuntimeError("Missing OLLAMA_MODEL in .env")


client = Client(host=HOST)


@dataclass
class MemoryUpdateResult:
    memory: ReaderMemory
    source: str
    warning: str = ""


SECTION_NAMES = {
    "abstract": "Abstract",
    "introduction": "Introduction",
    "related work": "Related Work",
    "background": "Background",
    "method": "Method",
    "methods": "Method",
    "results": "Results",
    "discussion": "Discussion",
    "conclusion": "Conclusion",
}


TOPIC_HINTS = [
    "contrastive loss",
    "self-attention",
    "attention mechanism",
    "positive pair",
    "negative pair",
    "representation learning",
    "embedding space",
    "loss function",
    "encoder",
    "decoder",
    "transformer",
    "dataset",
    "evaluation metric",
]


def _detect_section(text: str, previous_section: str) -> str:
    lower_text = text.lower()

    for phrase, label in SECTION_NAMES.items():
        if re.search(rf"\b{re.escape(phrase)}\b", lower_text):
            return label

    return previous_section


def _detect_topic(text: str, previous_topic: str) -> str:
    lower_text = text.lower()

    for topic in TOPIC_HINTS:
        if topic in lower_text:
            return topic

    question_match = re.search(
        r"(?:understand|about|how)\s+([A-Za-z][A-Za-z0-9 \-]{2,60}?)(?:\s+(?:works?|means?|is|are)|[?.!,])",
        text,
        flags=re.IGNORECASE,
    )

    if question_match:
        candidate = question_match.group(1).strip()
        if len(candidate) >= 3:
            return candidate

    return previous_topic


def _fallback_cognitive_update(
    previous_memory: ReaderMemory,
    observation: Observation,
    effective_excerpt: str,
) -> CognitiveMemoryUpdate:
    """Rule-based fallback when the local model is unavailable."""

    evidence = f"{observation.text}\n{effective_excerpt}"

    section = _detect_section(
        evidence,
        previous_memory.reading_section,
    )

    topic = _detect_topic(
        evidence,
        previous_memory.current_topic,
    )

    confusion = previous_memory.confusion_level

    if observation.event_type == "explicit_question":
        confusion = 3
    elif observation.event_type == "repeated_reading":
        confusion = max(confusion, 2)
    elif observation.event_type == "long_pause":
        confusion = max(confusion, 1)

    if observation.feedback_kind == "still_confused":
        confusion = 3

    if observation.event_type == "explicit_question":
        need = "understand_concept"
    elif observation.event_type == "repeated_reading":
        need = "understand_concept"
    elif observation.event_type == "section_change":
        need = "navigate_paper"
    elif observation.event_type == "long_pause" and confusion >= 2:
        need = "understand_concept"
    else:
        need = previous_memory.inferred_need

    concepts: list[str] = []

    if topic and topic != "Unknown":
        concepts.append(topic)

    if confusion >= 2 and topic != "Unknown":
        summary = (
            f"The reader appears to be struggling with {topic} "
            f"while reading the {section} section."
        )
    elif section != "Unknown":
        summary = f"The reader is currently reading the {section} section."
    else:
        summary = "The reader has provided limited evidence about their state."

    return CognitiveMemoryUpdate(
        reading_section=section,
        current_topic=topic,
        inferred_need=need,
        confusion_level=confusion,
        confusing_concepts=concepts,
        memory_summary=summary,
    )


def update_memory(
    previous_memory: ReaderMemory,
    observation: Observation,
) -> MemoryUpdateResult:
    """
    Update only cognitive reader state using DeepSeek.

    If the local model cannot be reached or returns invalid output,
    the function uses a deterministic fallback instead of crashing.
    """

    effective_title = observation.paper_title or previous_memory.paper_title
    effective_excerpt = (
        observation.paper_excerpt or previous_memory.current_excerpt
    )

    previous_cognitive_memory = CognitiveMemoryUpdate(
        reading_section=previous_memory.reading_section,
        current_topic=previous_memory.current_topic,
        inferred_need=previous_memory.inferred_need,
        confusion_level=previous_memory.confusion_level,
        confusing_concepts=previous_memory.confusing_concepts,
        memory_summary=previous_memory.memory_summary,
    )

    observation_for_model = {
        "text": observation.text,
        "event_type": observation.event_type,
        "feedback_kind": observation.feedback_kind,
    }

    system_prompt = """
You are the memory component of a non-intrusive scientific-paper reading assistant.

Update only the reader's cognitive state from previous memory, one observation,
and optional paper context.

Extraction rules:
- If a standard section heading is explicitly mentioned, use it as reading_section.
- Standard headings include Abstract, Introduction, Related Work, Background,
  Method, Results, Discussion, and Conclusion.
- current_topic must be a substantive concept, method, metric, dataset, or claim.
- current_topic must not merely repeat a section heading such as Method.
- Use the supplied paper excerpt only as evidence.
- Use "Unknown" when evidence is insufficient.

Important constraints:
- Do not invent paper-specific facts.
- Preserve useful prior information unless new evidence contradicts it.
- Never mention turns, interventions, counters, scores, policies, or hidden state.
- Return only valid JSON matching the supplied schema.
"""

    user_prompt = f"""
Previous cognitive memory:
{previous_cognitive_memory.model_dump_json(indent=2)}

New observation:
{json.dumps(observation_for_model, ensure_ascii=False, indent=2)}

Paper title:
{effective_title or "Not provided"}

Current excerpt:
{effective_excerpt or "Not provided"}

Rules:
- confusion_level:
  0 = no evidence of confusion
  1 = mild uncertainty
  2 = repeated difficulty or clear uncertainty
  3 = explicit question or strong confusion
- Keep confusing_concepts short and evidence-based.
- Keep memory_summary under 70 words.
"""

    warning = ""
    source = "llm"

    try:
        response = client.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            format=CognitiveMemoryUpdate.model_json_schema(),
            think=False,
            options={
                "temperature": 0,
                "num_ctx": 4096,
                "num_predict": 350,
            },
        )

        cognitive_update = CognitiveMemoryUpdate.model_validate_json(
            response.message.content
        )

    except Exception as error:
        cognitive_update = _fallback_cognitive_update(
            previous_memory,
            observation,
            effective_excerpt,
        )
        source = "fallback"
        warning = (
            "The local model was unavailable or returned invalid structured "
            f"output. A deterministic fallback was used ({type(error).__name__})."
        )

    recent_observations = [
        *previous_memory.recent_observations,
        observation.text,
    ][-5:]

    new_turn_count = min(
        previous_memory.turns_since_last_intervention + 1,
        999,
    )

    memory = ReaderMemory(
        **cognitive_update.model_dump(),
        paper_title=effective_title,
        current_excerpt=effective_excerpt,
        interruption_preference=previous_memory.interruption_preference,
        feedback_summary=previous_memory.feedback_summary,
        turns_since_last_intervention=new_turn_count,
        total_interventions=previous_memory.total_interventions,
        last_intervention_topic=previous_memory.last_intervention_topic,
        recent_observations=recent_observations,
    )

    return MemoryUpdateResult(
        memory=memory,
        source=source,
        warning=warning,
    )