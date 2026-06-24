import json
from pathlib import Path

from agent.models import ReaderMemory


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

SESSION_PATH = OUTPUTS_DIR / "session_state.json"
LOG_PATH = OUTPUTS_DIR / "interaction_log.jsonl"


def ensure_output_directory() -> None:
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)


def load_session_state() -> tuple[ReaderMemory, list[dict]]:
    """Load previous browser-session memory if it exists."""

    ensure_output_directory()

    if not SESSION_PATH.exists():
        return ReaderMemory(), []

    try:
        data = json.loads(SESSION_PATH.read_text(encoding="utf-8"))

        memory = ReaderMemory.model_validate(
            data.get("memory", {})
        )

        history = data.get("history", [])

        if not isinstance(history, list):
            history = []

        return memory, history[-100:]

    except Exception:
        return ReaderMemory(), []


def save_session_state(
    memory: ReaderMemory,
    history: list[dict],
) -> None:
    """Persist current memory and a bounded interaction history."""

    ensure_output_directory()

    data = {
        "memory": memory.model_dump(mode="json"),
        "history": history[-100:],
    }

    temporary_path = SESSION_PATH.with_suffix(".tmp")

    temporary_path.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    temporary_path.replace(SESSION_PATH)


def append_interaction_log(record: dict) -> None:
    """Append one interaction to a JSONL audit log."""

    ensure_output_directory()

    with LOG_PATH.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


def clear_persisted_data() -> None:
    """Delete saved session memory and local audit logs."""

    for path in [SESSION_PATH, LOG_PATH]:
        if path.exists():
            path.unlink()


def export_session_json(
    memory: ReaderMemory,
    history: list[dict],
) -> str:
    """Return current session as downloadable JSON text."""

    data = {
        "memory": memory.model_dump(mode="json"),
        "history": history,
    }

    return json.dumps(
        data,
        ensure_ascii=False,
        indent=2,
    )