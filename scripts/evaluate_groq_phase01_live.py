"""Reviewed live Groq acceptance checks for NeoByte Phase 01.

Every outbound Chat Completions payload is printed in full and requires a local
SEND confirmation. The guard rejects known student names, USNs, email addresses
and phone numbers. Check every payload for other personal data before approving.

Run from the repository root:
    python scripts/evaluate_groq_phase01_live.py --suite synthetic
    python scripts/evaluate_groq_phase01_live.py --suite project
    python scripts/evaluate_groq_phase01_live.py --suite all
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from rag.llm_client import GroqClientError, GroqConfig, GroqLLMClient  # noqa: E402
from rag.privacy import EMAIL, PHONE, STUDENT_ID, student_names  # noqa: E402


SYNTHETIC_SYSTEM = (
    "You are taking part in a short synthetic-data test. Use only the supplied "
    "fictional facts and conversation. If they do not contain an answer, say so. "
    "Keep replies to one sentence."
)


def load_local_groq_environment() -> None:
    """Load GROQ_* settings from .env without ever echoing their values."""
    env_file = ROOT / ".env"
    if not env_file.exists():
        return
    for raw_line in env_file.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        if not name.startswith("GROQ_") or name in os.environ:
            continue
        value = value.strip().strip("\"'")
        if value and value != "your_groq_api_key_here":
            os.environ[name] = value


class ReviewedCompletions:
    """Show the exact SDK payload and stop unless it is explicitly approved."""

    def __init__(self, delegate: Any):
        self.delegate = delegate
        self.calls: list[dict[str, Any]] = []
        self.last_payload: dict[str, Any] | None = None
        self.review_seconds = 0.0

    @staticmethod
    def _validate_payload(payload: dict[str, Any]) -> None:
        serialized = "\n".join(message["content"] for message in payload["messages"])
        if student_names().search(serialized):
            raise GroqClientError("Blocked: outbound request contains a known student name.")
        if STUDENT_ID.search(serialized):
            raise GroqClientError("Blocked: outbound request contains a student USN.")
        if EMAIL.search(serialized):
            raise GroqClientError("Blocked: outbound request contains an email address.")
        if PHONE.search(serialized):
            raise GroqClientError("Blocked: outbound request contains a phone number.")

    def create(self, **payload: Any) -> Any:
        self._validate_payload(payload)
        self.last_payload = payload
        review_started = time.perf_counter()
        print("\n--- COMPLETE OUTBOUND GROQ REQUEST (credential omitted) ---", flush=True)
        print(json.dumps(payload, ensure_ascii=False, indent=2), flush=True)
        try:
            approval = input("Type SEND to transmit this exact request: ").strip()
        except EOFError as error:
            raise RuntimeError("Blocked: interactive payload review is required.") from error
        if approval != "SEND":
            raise RuntimeError("Stopped before sending the outbound request.")

        started = time.perf_counter()
        self.review_seconds += started - review_started
        try:
            response = self.delegate.create(**payload)
        except Exception as error:
            self.calls.append({
                "elapsed_ms": (time.perf_counter() - started) * 1000,
                "error": type(error).__name__,
            })
            raise
        usage = getattr(response, "usage", None)
        choices = getattr(response, "choices", None) or []
        message = getattr(choices[0], "message", None) if choices else None
        content = getattr(message, "content", None)
        self.calls.append({
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "prompt_tokens": getattr(usage, "prompt_tokens", None),
            "completion_tokens": getattr(usage, "completion_tokens", None),
            "finish_reason": getattr(choices[0], "finish_reason", None) if choices else None,
            "content_type": type(content).__name__,
            "content_characters": len(content) if isinstance(content, str) else None,
            "reasoning_present": bool(getattr(message, "reasoning", None)),
        })
        print(
            "Provider response metadata: "
            f"finish_reason={self.calls[-1]['finish_reason']!r}, "
            f"content_type={self.calls[-1]['content_type']}, "
            f"content_characters={self.calls[-1]['content_characters']}, "
            f"reasoning_present={self.calls[-1]['reasoning_present']}, "
            f"prompt_tokens={self.calls[-1]['prompt_tokens']}, "
            f"completion_tokens={self.calls[-1]['completion_tokens']}, "
            f"latency_ms={self.calls[-1]['elapsed_ms']:.0f}"
        )
        return response


def make_reviewed_client() -> tuple[GroqLLMClient, ReviewedCompletions]:
    load_local_groq_environment()
    if not os.getenv("GROQ_API_KEY", "").strip():
        raise RuntimeError("GROQ_API_KEY is not configured in the process or local .env.")
    inner = GroqLLMClient(config=GroqConfig.from_env())
    gate = ReviewedCompletions(inner.client.chat.completions)
    inner.client = SimpleNamespace(chat=SimpleNamespace(completions=gate))
    return inner, gate


def print_answer(label: str, answer: str, sources: list[dict[str, Any]] | None = None) -> None:
    print(f"\n[{label}] {answer}")
    for source in sources or []:
        print(f"  Evidence: {source.get('record_id') or source.get('id') or source.get('title')}"
              f" | {source.get('source_label') or source.get('url') or source.get('source')}")


def pipeline_turn(
    pipeline: Any,
    label: str,
    question: str,
    history: list[dict[str, str]] | None = None,
    *,
    conversation_id: str,
) -> tuple[Any, float]:
    gate: ReviewedCompletions = pipeline.llm_client.client.chat.completions
    gate.last_payload = None  # A local answer must not inherit the previous payload.
    previous_review = gate.review_seconds
    started = time.perf_counter()
    result = pipeline.answer(question, history=history, conversation_id=conversation_id)
    wall_seconds = time.perf_counter() - started
    review_seconds = gate.review_seconds - previous_review
    elapsed_ms = (wall_seconds - review_seconds) * 1000
    print_answer(label, result.answer, result.source_details)
    if result.selected_chunks:
        print("  Selected evidence IDs: " + ", ".join(
            str(item.get("id", "unknown")) for item in result.selected_chunks
        ))
    else:
        print("  Selected evidence IDs: none")
    print(f"  Turn excluding manual review: {elapsed_ms:.0f} ms "
          f"(review {review_seconds:.1f} s, wall {wall_seconds:.1f} s)")
    return result, elapsed_ms


def add_turn(history: list[dict[str, str]], question: str, answer: str) -> None:
    history.extend([
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
    ])


def synthetic_suite(client: GroqLLMClient) -> None:
    print("\n=== Synthetic live connectivity and multi-turn check ===")
    history: list[dict[str, str]] = []
    first = "Synthetic setup: fictional Lab Orion has 9 blue lamps. Confirm exactly: Synthetic context recorded."
    first_result = client.generate([
        {"role": "system", "content": SYNTHETIC_SYSTEM},
        {"role": "user", "content": first},
    ], max_tokens=client.config.max_tokens, temperature=0)
    print_answer("Synthetic setup", first_result.text)
    add_turn(history, first, first_result.text)

    follow_up = "How many blue lamps does Lab Orion have?"
    second_result = client.generate([
        {"role": "system", "content": SYNTHETIC_SYSTEM},
        *history,
        {"role": "user", "content": follow_up},
    ], max_tokens=client.config.max_tokens, temperature=0)
    print_answer("Synthetic follow-up", second_result.text)
    if not re.search(r"\b9\b", second_result.text):
        raise RuntimeError("Synthetic recall failed.")
    else:
        print("  RESULT: PASS — synthetic fact recalled across turns.")
    successful = [entry for entry in getattr(client.client.chat.completions, "calls", []) if "prompt_tokens" in entry]
    if successful:
        print(
            "Synthetic totals: "
            f"prompt_tokens={sum(entry.get('prompt_tokens') or 0 for entry in successful)}, "
            f"completion_tokens={sum(entry.get('completion_tokens') or 0 for entry in successful)}"
        )


def project_suite(
    client: GroqLLMClient,
    gate: ReviewedCompletions,
    *,
    skip_identity: bool = False,
    skip_original: bool = False,
    start_at: str = "identity",
) -> None:
    # Apply offline flags before importing Hugging Face libraries; only Groq is
    # allowed to receive reviewed outbound requests during this evaluation.
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    from rag.rag_pipeline import JNNCERAGPipeline  # noqa: PLC0415

    pipeline = JNNCERAGPipeline(llm_client=client)
    print("\n=== NeoByte live project and institutional checks ===")

    stages = ("identity", "original", "department", "topic", "unanswerable", "isolation")
    if skip_identity and start_at == "identity":
        start_at = "original"
    if skip_original and start_at in {"identity", "original"}:
        start_at = "department"
    start_index = stages.index(start_at)

    def should_run(stage: str) -> bool:
        return stages.index(stage) >= start_index

    if not should_run("identity"):
        print("Skipping identity sequence by explicit resume selection.")
    else:
        history: list[dict[str, str]] = []
        identity_turns = [
            "Who created you?",
            "Who guided them?",
            "Which department are they from?",
            "What is their project about?",
        ]
        for index, question in enumerate(identity_turns, start=1):
            result, _ = pipeline_turn(
                pipeline, f"Identity sequence {index}", question, history,
                conversation_id="phase01-approved-identity-sequence",
            )
            add_turn(history, question, result.answer)

    if not should_run("original"):
        print("Skipping original reproduction by explicit resume selection.")
    else:
        print("\n=== Original fragmented-follow-up reproduction ===")
        failure_history: list[dict[str, str]] = []
        for index, question in enumerate((
            "Who are the creators of you?",
            "Who guided them?",
            "The guide.",
        ), start=1):
            result, _ = pipeline_turn(
                pipeline, f"Original failure sequence {index}", question, failure_history,
                conversation_id="phase01-original-follow-up-reproduction",
            )
            add_turn(failure_history, question, result.answer)

    department_history: list[dict[str, str]] = []
    if should_run("department"):
        print("\n=== Department context, citation, and follow-up checks ===")
        first_question = "What undergraduate programme does JNNCE list for EEE?"
        first_result, _ = pipeline_turn(
            pipeline, "EEE programme", first_question, department_history,
            conversation_id="phase01-eee-context",
        )
        add_turn(department_history, first_question, first_result.answer)
        next_question = "How many seats does it have?"
        second_result, _ = pipeline_turn(
            pipeline, "EEE intake follow-up", next_question, department_history,
            conversation_id="phase01-eee-context",
        )
        add_turn(department_history, next_question, second_result.answer)
        valid_citations = bool(second_result.source_details) and all(
            detail.get("url") or detail.get("source_label")
            for detail in second_result.source_details
        )
        print(f"  Citation provenance present: {'PASS' if valid_citations else 'FAIL'}")
    else:
        print("Skipping department checks by explicit resume selection.")

    if should_run("topic"):
        print("\n=== Topic switch ===")
        topic_result, _ = pipeline_turn(
            pipeline,
            "Standalone topic after JNNCE thread",
            "What is a transformer in an electrical power system?",
            department_history,
            conversation_id="phase01-eee-context",
        )
        topic_prompt = "\n".join(
            message["content"] for message in gate.last_payload.get("messages", [])
        ) if getattr(gate, "last_payload", None) else ""
        print(f"  Topic-switch answer generated: {'yes' if topic_result.generation else 'no (local route)'}")
        print(f"  Previous EEE answer present in latest request: {'yes' if department_history and department_history[-1]['content'] in topic_prompt else 'no'}")
    else:
        print("Skipping topic-switch check by explicit resume selection.")

    if should_run("unanswerable"):
        print("\n=== Hallucination resistance / unanswerable question ===")
        unanswerable, _ = pipeline_turn(
            pipeline,
            "Unpublished institutional date",
            "What is the exact EEE cutoff rank for JNNCE's 2028 admission cycle?",
            conversation_id="phase01-unanswerable",
        )
        prompt_text = "\n".join(
            message["content"] for message in gate.last_payload.get("messages", [])
        ) if getattr(gate, "last_payload", None) else ""
        print(f"  Retrieved evidence supplied to model: {'yes' if '[Context 1]' in prompt_text else 'no'}")
    else:
        print("Skipping unanswerable check not selected for this resume.")

    if should_run("isolation"):
        print("\n=== Conversation isolation with synthetic histories ===")
        history_a = [
            {"role": "user", "content": "For this fictional test, gadget Cedar has a silver label."},
            {"role": "assistant", "content": "Understood. I will use that fictional fact in this chat."},
        ]
        history_b = [
            {"role": "user", "content": "For this fictional test, gadget Maple has an amber label."},
            {"role": "assistant", "content": "Understood. I will use that fictional fact in this chat."},
        ]
        isolated_a, _ = pipeline_turn(
            pipeline, "Conversation A", "What color is its label?", history_a,
            conversation_id="phase01-isolation-a",
        )
        isolated_b, _ = pipeline_turn(
            pipeline, "Conversation B", "What color is its label?", history_b,
            conversation_id="phase01-isolation-b",
        )
        print("  Inspect each complete request above: A should contain only Cedar/silver; B only Maple/amber.")
        print(f"  Expected color terms present: A={'silver' in isolated_a.answer.casefold()}, B={'amber' in isolated_b.answer.casefold()}")
    else:
        print("Skipping isolation checks not selected for this resume.")

    successful = [entry for entry in gate.calls if "prompt_tokens" in entry]
    prompt_tokens = sum(entry.get("prompt_tokens") or 0 for entry in successful)
    completion_tokens = sum(entry.get("completion_tokens") or 0 for entry in successful)
    print("\n=== Live provider totals for this run ===")
    print(f"Successful Groq requests: {len(successful)}")
    print(f"Total prompt tokens: {prompt_tokens}")
    print(f"Total completion tokens: {completion_tokens}")
    if successful:
        latencies = [entry["elapsed_ms"] for entry in successful]
        print(f"Provider latency ms (min / mean / max): {min(latencies):.0f} / {sum(latencies)/len(latencies):.0f} / {max(latencies):.0f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=("synthetic", "project", "all"), default="all")
    parser.add_argument(
        "--skip-identity",
        action="store_true",
        help="Resume without rerunning the identity sequence; use only after reviewing its prior output.",
    )
    parser.add_argument(
        "--skip-original",
        action="store_true",
        help="Resume without rerunning the original reproduction; use only after reviewing its prior output.",
    )
    parser.add_argument(
        "--start-at",
        choices=("identity", "original", "department", "topic", "unanswerable", "isolation"),
        default="identity",
        help="Resume at a selected section; review earlier output before treating skipped checks as complete.",
    )
    args = parser.parse_args()
    try:
        client, gate = make_reviewed_client()
        print(f"Groq model configured: {client.config.model}")
        print("Credential configured. Known name, USN, email and phone guards active.")
        if args.suite in {"synthetic", "all"}:
            synthetic_suite(client)
        if args.suite in {"project", "all"}:
            project_suite(
                client,
                gate,
                skip_identity=args.skip_identity,
                skip_original=args.skip_original,
                start_at=args.start_at,
            )
    except (GroqClientError, RuntimeError) as error:
        print(f"LIVE CHECK STOPPED: {error}", file=sys.stderr)
        return 2
    except Exception as error:
        print(f"LIVE CHECK FAILED: {type(error).__name__}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
