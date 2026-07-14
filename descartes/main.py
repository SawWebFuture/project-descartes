"""CLI entry — Project Descartes, The Minimal Loop."""

from __future__ import annotations

import argparse
import asyncio
import sys

from dotenv import load_dotenv

from descartes.react import build_agent, run_react_loop


BANNER = """\
╔══════════════════════════════════════════════════════════╗
║  Project Descartes — The Minimal Loop                    ║
║  Cogito, ergo… I call a tool and observe.                ║
╚══════════════════════════════════════════════════════════╝
"""


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="descartes",
        description="Raw ReAct loop on PydanticAI with explicit cognitive steps.",
    )
    parser.add_argument(
        "prompt",
        nargs="?",
        help="Single-shot question. Omit for an interactive REPL.",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Override DESCARTES_MODEL (e.g. openai:gpt-4.1).",
    )
    return parser.parse_args(argv)


async def _repl(model: str | None) -> None:
    agent = build_agent(model)
    print(BANNER)
    print("Type a question. Doubt is the method; tools are the proof. (Ctrl-D to exit)\n")
    while True:
        try:
            prompt = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nFarewell.")
            return
        if not prompt:
            continue
        if prompt.lower() in {"exit", "quit", ":q"}:
            print("Farewell.")
            return
        print()
        await run_react_loop(prompt, agent=agent)
        print()


async def _oneshot(prompt: str, model: str | None) -> int:
    print(BANNER)
    await run_react_loop(prompt, model=model)
    print()
    return 0


def main(argv: list[str] | None = None) -> None:
    load_dotenv()
    args = parse_args(argv)
    if args.prompt:
        raise SystemExit(asyncio.run(_oneshot(args.prompt, args.model)))
    asyncio.run(_repl(args.model))


if __name__ == "__main__":
    main(sys.argv[1:])
