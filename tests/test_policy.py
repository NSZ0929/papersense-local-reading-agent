from agent.models import Observation, ReaderMemory
from agent.policy import decide_intervention


def test_explicit_question_always_intervenes():
    memory = ReaderMemory(
        current_topic="contrastive loss",
        inferred_need="understand_concept",
        confusion_level=3,
    )

    observation = Observation(
        text="The reader asks how contrastive loss works.",
        event_type="explicit_question",
    )

    decision = decide_intervention(memory, observation)

    assert decision.should_intervene is True
    assert decision.score == 100
    assert decision.action == "clarify_concept"


def test_normal_reading_stays_silent():
    memory = ReaderMemory(
        reading_section="Introduction",
        current_topic="representation learning",
        inferred_need="none",
        confusion_level=0,
    )

    observation = Observation(
        text="The reader continues reading the introduction.",
        event_type="reading_progress",
    )

    decision = decide_intervention(memory, observation)

    assert decision.should_intervene is False
    assert decision.action == "stay_silent"


def test_cooldown_blocks_unsolicited_help():
    memory = ReaderMemory(
        current_topic="contrastive loss",
        inferred_need="understand_concept",
        confusion_level=3,
        turns_since_last_intervention=1,
        interruption_preference="normal",
    )

    observation = Observation(
        text="The reader rereads the paragraph.",
        event_type="repeated_reading",
    )

    decision = decide_intervention(memory, observation)

    assert decision.should_intervene is False
    assert "Cooldown active" in decision.reasons[0]


def test_repeated_difficulty_can_trigger_help():
    memory = ReaderMemory(
        current_topic="contrastive loss",
        inferred_need="understand_concept",
        confusion_level=2,
        turns_since_last_intervention=10,
    )

    observation = Observation(
        text="The reader rereads the explanation repeatedly.",
        event_type="repeated_reading",
    )

    decision = decide_intervention(memory, observation)

    assert decision.should_intervene is True
    assert decision.action == "clarify_concept"


def test_still_confused_feedback_triggers_follow_up():
    memory = ReaderMemory(
        current_topic="contrastive loss",
        inferred_need="understand_concept",
        confusion_level=3,
    )

    observation = Observation(
        text="The reader is still confused.",
        event_type="help_feedback",
        feedback_kind="still_confused",
    )

    decision = decide_intervention(memory, observation)

    assert decision.should_intervene is True
    assert decision.score == 95


def test_too_intrusive_feedback_stays_silent():
    memory = ReaderMemory(
        current_topic="contrastive loss",
        inferred_need="understand_concept",
        confusion_level=2,
    )

    observation = Observation(
        text="The assistant interrupted too often.",
        event_type="help_feedback",
        feedback_kind="too_intrusive",
    )

    decision = decide_intervention(memory, observation)

    assert decision.should_intervene is False
    assert decision.action == "stay_silent"