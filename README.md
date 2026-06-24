# PaperSense

PaperSense is a non-intrusive local AI assistant designed to support scientific-paper reading.

It uses a local DeepSeek R1 model through Ollama to infer a reader's likely needs, maintain reader memory, decide whether an interruption is useful, and generate concise assistance only when appropriate.

## Key Features

* Local DeepSeek R1 inference through Ollama
* Structured reader memory
* Observation-based reading support
* Explainable Python intervention policy
* Cooldown mechanism to avoid excessive interruptions
* Paper title and excerpt grounding
* Optional PDF page text extraction
* Reader feedback: Helpful, Still confused, and Too intrusive
* Persistent local session memory and JSONL interaction logs
* JSON export of session data
* Fallback behaviour when the local model is unavailable
* Unit tests for intervention policy rules

## Architecture

```text
Reader observation
        ↓
LLM memory update
        ↓
ReaderMemory
        ↓
Python intervention policy
        ↓
Stay silent / intervene
        ↓
LLM reader-facing assistance
```

The local LLM handles semantic interpretation and language generation. Deterministic Python rules control intervention timing, cooldown behaviour, and reader preference handling.

## Requirements

* Python 3.11 or newer
* Ollama
* A local Ollama model

The project was tested with:

```text
deepseek-r1:8b
```

## Installation

Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install dependencies:

```powershell
python -m pip install -r requirements.txt
```

Create a `.env` file:

```env
OLLAMA_HOST=http://127.0.0.1:11434
OLLAMA_MODEL=deepseek-r1:8b
```

Start Ollama in a separate terminal:

```powershell
ollama serve
```

Run the application:

```powershell
streamlit run app.py
```

## Testing

Run the policy tests:

```powershell
python -m pytest -q
```

## Limitations

* Reader observations are manually simulated rather than collected through a browser extension or PDF reader telemetry.
* PDF support relies on extractable text and does not include OCR for scanned documents.
* The assistant uses a current excerpt or selected PDF page, rather than full-document retrieval.
* The application is designed for a local single-user workflow.

## Project Structure

```text
agent/
  engine.py              Complete Agent pipeline
  memory_updater.py      LLM-based memory update with fallback
  models.py              Pydantic data models
  policy.py              Explainable intervention rules
  responder.py           Reader-facing response generation
  storage.py             Session persistence and logs

tests/
  test_policy.py         Unit tests
  conftest.py            Test import configuration

app.py                   Streamlit interface
requirements.txt         Python dependencies
```
