import os
from pathlib import Path

from dotenv import load_dotenv
from ollama import Client

from agent.models import (
    AssistanceDecision,
    Observation,
    ReaderMemory,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
load_dotenv(PROJECT_ROOT / ".env")

HOST = os.getenv("OLLAMA_HOST", "http://127.0.0.1:11434")
MODEL = os.getenv("OLLAMA_MODEL")

if not MODEL:
    raise RuntimeError("Missing OLLAMA_MODEL in .env")


client = Client(host=HOST)


def action_instruction(action: str) -> str:
    """Map policy action to response-generation objective."""

    instructions = {
        "clarify_concept": (
            "Explain the confusing concept clearly. Use a simple example when helpful."
        ),
        "summarize_section": (
            "Summarize the likely purpose of the current section in a few sentences."
        ),
        "ask_check_question": (
            "Ask exactly one short question that checks the reader's understanding."
        ),
        "offer_navigation": (
            "Suggest one useful next reading step or link between paper sections."
        ),
    }

    return instructions.get(
        action,
        "Offer one concise and useful reading suggestion.",
    )


def trim_words(text: str, limit: int = 120) -> str:
    """Keep model output compact for a non-intrusive interface."""

    words = text.split()

    if len(words) <= limit:
        return text.strip()

    return " ".join(words[:limit]).strip() + "…"


def fallback_assistance(
    memory: ReaderMemory,
    decision: AssistanceDecision,
) -> str:
    """Safe deterministic response when local generation fails."""

    topic = memory.current_topic

    if topic == "Unknown":
        topic = "the current paragraph"

    if memory.current_excerpt:
        return (
            f"Based on the supplied excerpt, focus on how {topic} is used in "
            "the current section. Identify the inputs, the objective, and what "
            "the method is trying to make similar or different."
        )

    return (
        f"It looks like {topic} may be the main difficulty. "
        "Try identifying its input, output, and purpose in the current section."
    )


def generate_assistance(
    memory: ReaderMemory,
    observation: Observation,
    decision: AssistanceDecision,
) -> str:
    """Generate one concise reader-facing intervention."""

    if not decision.should_intervene:
        return ""

    feedback_hint = ""

    if "not sufficient" in memory.feedback_summary.lower():
        feedback_hint = (
            "The reader previously reported remaining confusion. "
            "Use simpler language and include one concrete example."
        )

    system_prompt = """
You are a concise and non-intrusive scientific-paper reading assistant.

Your message will be shown directly to a reader.

Rules:
- Be accurate, calm, concise, and useful.
- Use supplied paper context only when it supports your statement.
- If an excerpt is available, connect your explanation to it when possible.
- Do not claim to have read the entire paper.
- Do not invent paper-specific methods, equations, datasets, results, or claims.
- If the excerpt is insufficient, say your explanation is general.
- Do not mention prompts, memory, policies, scores, interventions, or hidden state.
- Write at most 120 words.
- Use the same language as the reader's observation whenever possible.
"""

    user_prompt = f"""
Reader state:
- Paper title: {memory.paper_title or "Not provided"}
- Current section: {memory.reading_section}
- Current topic: {memory.current_topic}
- Inferred need: {memory.inferred_need}
- Confusion level: {memory.confusion_level}/3
- Confusing concepts: {", ".join(memory.confusing_concepts) or "Unknown"}

Current paper excerpt:
{memory.current_excerpt or "No excerpt was provided."}

Latest reader observation:
{observation.text}

Requested support:
{action_instruction(decision.action)}

Additional feedback:
{feedback_hint or "None"}

Generate one short reader-facing message now.
"""

    try:
        response = client.chat(
            model=MODEL,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            think=False,
            options={
                "temperature": 0.2,
                "num_ctx": 4096,
                "num_predict": 300,
            },
        )

        message = response.message.content.strip()

        if not message:
            return fallback_assistance(memory, decision)

        return trim_words(message)

    except Exception:
        return fallback_assistance(memory, decision)