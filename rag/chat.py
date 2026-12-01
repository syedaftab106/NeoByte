"""Interactive client for a deployed JNNCE assistant backend."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.backend_client import BackendClient, BackendClientError


def print_answer(client: BackendClient, question: str, show_source: bool) -> None:
    result = client.chat(question)
    print(result["answer"])
    if show_source and result.get("sources"):
        print("Sources: " + ", ".join(result["sources"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="JNNCE assistant backend client")
    parser.add_argument("--no-source", action="store_true", help="hide source lines")
    parser.add_argument("--question", help="answer one question and exit")
    args = parser.parse_args()

    try:
        client = BackendClient()
    except BackendClientError as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2)

    if args.question:
        try:
            print_answer(client, args.question, not args.no_source)
        except BackendClientError as error:
            print(f"Error: {error}", file=sys.stderr)
            raise SystemExit(1)
        return

    print("JNNCE Assistant (type 'exit' to quit)")
    while True:
        try:
            question = input("\nEnter your question:\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in {"exit", "quit"}:
            return
        if not question:
            continue
        try:
            print_answer(client, question, not args.no_source)
        except BackendClientError as error:
            print(f"Error: {error}")


if __name__ == "__main__":
    main()
