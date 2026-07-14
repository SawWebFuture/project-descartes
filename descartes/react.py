"""The Minimal Loop — Reason → Act → Observe, made visible."""

from __future__ import annotations

import os
from typing import Any

from pydantic_ai import (
    Agent,
    AgentRunResultEvent,
    FunctionToolCallEvent,
    FunctionToolResultEvent,
    PartDeltaEvent,
    PartStartEvent,
    TextPartDelta,
    ThinkingPartDelta,
)
from pydantic_ai.messages import TextPart, ThinkingPart

from descartes.tools import CalculateArgs, ExecutePythonArgs, calculate, execute_python

SYSTEM_PROMPT = """\
You are René Descartes' computational double: methodical, precise, and skeptical.

Doubt every claim that is not backed by a tool observation.
If a quantity, computation, or factual derivation can be verified in the Python
runtime, you MUST call a tool before answering. Do not invent numbers.

Cognitive discipline:
1. Think briefly about what would constitute a physical proof.
2. Call the appropriate tool with exact arguments.
3. Treat the observation as the only admissible evidence.
4. Synthesize a final answer only after observations are in hand.

Prefer `calculate` for pure arithmetic.
Prefer `execute_python` when you need iteration, math helpers, or multi-step logic.
In `execute_python`, `math` is already available — do not import modules.
"""


def build_agent(model: str | None = None) -> Agent[None, str]:
    """Construct the ReAct agent with schema-validated tools."""
    resolved = model or os.getenv("DESCARTES_MODEL", "openai:gpt-4.1")

    agent: Agent[None, str] = Agent(
        resolved,
        output_type=str,
        system_prompt=SYSTEM_PROMPT,
        name="descartes",
    )

    @agent.tool_plain(name="execute_python")
    def execute_python_tool(args: ExecutePythonArgs) -> str:
        """Execute Python in a restricted runtime. Returns stdout and/or the final expression value."""
        return execute_python(args)

    @agent.tool_plain(name="calculate")
    def calculate_tool(args: CalculateArgs) -> str:
        """Evaluate a single arithmetic expression. Returns the numeric result as proof."""
        return calculate(args)

    return agent


def _fmt_args(args: str | dict[str, Any] | None) -> str:
    if args is None:
        return "{}"
    if isinstance(args, dict):
        return repr(args)
    return str(args)


async def run_react_loop(
    prompt: str,
    *,
    model: str | None = None,
    agent: Agent[None, str] | None = None,
) -> str:
    """
    Run one ReAct episode and print explicit cognitive steps:

      [THINKING]    → model analysis / chain-of-thought
      [TOOL CALL]   → function name + validated arguments
      [OBSERVATION] → raw tool return from the Python runtime
      [ANSWER]      → final synthesized response

    Text is buffered per model turn: if a tool call follows, it was thought;
    if the run ends, the resolved output is the answer. No duplicated tags.
    """
    agent = agent or build_agent(model)
    answer = ""
    text_buffer = ""

    def flush_thinking() -> None:
        nonlocal text_buffer
        if text_buffer.strip():
            print(f"[THINKING] {text_buffer.strip()}", flush=True)
        text_buffer = ""

    def absorb_text(chunk: str | None) -> None:
        nonlocal text_buffer
        if chunk:
            text_buffer += chunk

    async with agent.run_stream_events(prompt) as events:
        async for event in events:
            if isinstance(event, PartStartEvent):
                if isinstance(event.part, (ThinkingPart, TextPart)):
                    absorb_text(event.part.content)

            elif isinstance(event, PartDeltaEvent):
                if isinstance(event.delta, (ThinkingPartDelta, TextPartDelta)):
                    absorb_text(event.delta.content_delta)

            elif isinstance(event, FunctionToolCallEvent):
                flush_thinking()
                print(
                    f"[TOOL CALL] {event.part.tool_name}({_fmt_args(event.part.args)})",
                    flush=True,
                )

            elif isinstance(event, FunctionToolResultEvent):
                print(f"[OBSERVATION] {event.part.content}", flush=True)

            elif isinstance(event, AgentRunResultEvent):
                # Discard buffered final-turn text; the resolved output is canonical.
                text_buffer = ""
                result_text = event.result.output
                if isinstance(result_text, str) and result_text.strip():
                    answer = result_text
                    print(f"[ANSWER] {result_text}", flush=True)
                else:
                    print("[ANSWER] (empty)", flush=True)

    if not answer:
        print("[ANSWER] (empty)", flush=True)

    return answer
