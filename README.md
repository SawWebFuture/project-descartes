# Project Descartes — The Minimal Loop

A raw, elegant, zero-boilerplate **ReAct** (Reason + Act) loop on [PydanticAI](https://ai.pydantic.dev/).

No LangChain. No hidden graphs. Every cognitive step is printed to the console.

```
[THINKING]    → what the agent is analyzing
[TOOL CALL]   → exact function + arguments
[OBSERVATION] → raw output from the Python runtime
[ANSWER]      → final synthesized response
```

## Method

Doubt first. Tools second. Answers last.

The system prompt forbids inventing quantities. Arithmetic goes through `calculate`; anything needing iteration or `math` goes through `execute_python`. Both tools take a **Pydantic** argument model — the LLM↔Python boundary is schema-validated before any code runs.

## Setup

```bash
cd "Project Descartes (The Minimal Loop)"
# Requires Python ≥ 3.11 (3.13 recommended)
/opt/homebrew/bin/python3.13 -m venv .venv   # or: python3.11 -m venv .venv
source .venv/bin/activate
pip install -e .

cp .env.example .env
# set DESCARTES_MODEL and the matching provider API key
```

## Run

```bash
# interactive REPL
descartes

# one-shot
descartes "What is 17**5 + 42? Prove it."

# override model
descartes --model anthropic:claude-sonnet-4-5 "Sum the first 20 primes."
```

Or:

```bash
python -m descartes.main "What is the square root of 2, to 8 decimals?"
```

## Layout

| File | Role |
|------|------|
| `descartes/tools.py` | Pydantic arg schemas + restricted Python / arithmetic proofs |
| `descartes/react.py` | Agent + explicit event→tag mapping (`run_stream_events`) |
| `descartes/main.py` | CLI |

## Architectural rules (honored)

1. **No bloat** — PydanticAI agent + two tools. Nothing else.
2. **Explicit cognitive steps** — streamed events mapped to `[THINKING]` / `[TOOL CALL]` / `[OBSERVATION]` / `[ANSWER]`.
3. **Strict schema validation** — `ExecutePythonArgs` and `CalculateArgs` are Pydantic models; invalid args never reach the runtime.
