"""Retrieve, filter, and ground local LLM answers in JNNCE source chunks."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SCRAPER_DIR = PROJECT_ROOT / "scraper"
if str(SCRAPER_DIR) not in sys.path:
    sys.path.insert(0, str(SCRAPER_DIR))

import semantic_search  # noqa: E402

from rag.admissions_context import curated_ug_programme_records
from rag.llm_client import Generation, GroqLLMClient
from rag.prompt import build_general_messages, build_messages


MAX_CONTEXT_CHUNKS = 4
MAX_CHUNKS_PER_SOURCE = 2
MAX_CONTEXT_CHARACTERS = 6_000
MIN_SEMANTIC_SCORE = 0.18
NEAR_DUPLICATE_THRESHOLD = 0.82
DEFAULT_ANSWER_TOKEN_BUDGET = 140
EXPLICIT_DETAIL_REQUEST = re.compile(
    r"\b(?:in detail|detailed|comprehensive|exhaustive|step[- ]by[- ]step|"
    r"full details|complete guide|long version|elaborate|more detail|"
    r"list all|complete list|full list|every)\b",
    re.IGNORECASE,
)
INCORRECT_JNNCE_EXPANSION = re.compile(
    r"Jnanajyothi\s+Nrupatunga\s+Nanjundappa\s+College\s+of\s+Engineering",
    re.IGNORECASE,
)

MIN_ROUTING_SEMANTIC_SCORE = 0.30
GREETING_PATTERNS = (
    r"^(hi|hello|hey|good morning|good afternoon|good evening|namaste)[!. ]*$",
    r"^(thanks|thank you|thx|ok thanks|okay thanks)[!. ]*$",
    r"^(how are you|what's up|whats up)[?!. ]*$",
)


@dataclass(frozen=True)
class AnswerResult:
    answer: str
    sources: list[str]
    source_details: list[dict[str, Any]]
    selected_chunks: list[dict[str, Any]]
    retrieved_chunks: list[dict[str, Any]]
    generation: Generation | None


def _source_key(url: str) -> str:
    parsed = urlsplit(str(url))
    host = (parsed.hostname or "").lower().removeprefix("www.")
    path = parsed.path.rstrip("/") or "/"
    return f"{host}{path}?{parsed.query}"


def _evidence_excerpt(content: Any, query: str, limit: int = 360) -> str:
    """Return a short, verbatim-in-words passage from the selected context."""
    text = re.sub(r"\s+", " ", str(content or "")).strip()
    if not text:
        return ""

    sentences = re.split(r"(?<=[.!?])\s+", text)
    query_terms = {
        term for term in re.findall(r"[a-z0-9]+", query.casefold())
        if len(term) >= 3
    }
    if query_terms and len(sentences) > 1:
        ranked = [
            (len(query_terms & set(re.findall(r"[a-z0-9]+", sentence.casefold()))), -index, sentence)
            for index, sentence in enumerate(sentences)
        ]
        excerpt = max(ranked, default=(0, 0, text))[2]
        if not max(ranked, default=(0, 0, text))[0]:
            excerpt = text
    else:
        excerpt = text

    if len(excerpt) <= limit:
        return excerpt
    shortened = excerpt[:limit].rsplit(" ", 1)[0].rstrip(" ,;:-")
    return f"{shortened}…" if shortened else f"{excerpt[:limit - 1].rstrip()}…"


def source_details_for_chunks(
    chunks: list[dict[str, Any]], metadata: list[dict[str, Any]], query: str = "",
) -> list[dict[str, Any]]:
    """Resolve citations and attach a short excerpt from the selected context."""
    page_by_url: dict[str, dict[str, Any]] = {}
    for item in metadata:
        source = item.get("source")
        if not isinstance(source, str) or not source.startswith(("https://", "http://")):
            continue
        key = _source_key(source)
        existing = page_by_url.get(key)
        if existing is None or (
            existing.get("source_status") == "stale"
            and item.get("source_status") != "stale"
        ):
            page_by_url[key] = item

    details: list[dict[str, Any]] = []
    seen: set[str] = set()
    for chunk in chunks:
        urls = chunk.get("source_urls")
        if not isinstance(urls, list) or not urls:
            urls = [chunk.get("source", "")]
        for url_index, url in enumerate(urls):
            if not isinstance(url, str) or not url.startswith(("https://", "http://")):
                continue
            key = _source_key(url)
            if key in seen:
                continue
            seen.add(key)
            page = page_by_url.get(key, chunk)
            parsed = urlsplit(url)
            detail: dict[str, Any] = {
                "url": url,
                "title": str(chunk.get("title") or page.get("title") or "JNNCE source"),
                "domain": parsed.hostname or "",
                "status": str(chunk.get("source_status") or page.get("source_status") or "available"),
            }
            category = chunk.get("category") or page.get("category")
            if category:
                detail["category"] = str(category)
            data_as_of = chunk.get("data_as_of") or page.get("data_as_of")
            if data_as_of:
                detail["data_as_of"] = str(data_as_of)
            # Some overview chunks point to multiple related pages. Show the
            # retrieved excerpt once, alongside the primary citation only.
            if url_index == 0:
                excerpt = _evidence_excerpt(chunk.get("content"), query)
                if excerpt:
                    detail["excerpt"] = excerpt
            checked = page.get("fetched_at") or page.get("checked_at")
            if checked:
                detail["checked_at"] = str(checked)
            details.append(detail)
    return details


def content_terms(text: str) -> set[str]:
    return {
        term for term in re.findall(r"[a-z0-9]+", text.lower())
        if len(term) >= 3
    }


def is_near_duplicate(left: str, right: str) -> bool:
    """Use word-set overlap to avoid repeated source material in the prompt."""
    left_terms, right_terms = content_terms(left), content_terms(right)
    if not left_terms or not right_terms:
        return False
    return len(left_terms & right_terms) / len(left_terms | right_terms) >= NEAR_DUPLICATE_THRESHOLD


def response_token_budget(question: str, configured_limit: object = 300) -> int:
    """Bound ordinary answers while preserving room for explicitly detailed requests."""
    maximum = configured_limit if isinstance(configured_limit, int) and configured_limit > 0 else 300
    if EXPLICIT_DETAIL_REQUEST.search(question):
        return maximum
    return min(maximum, DEFAULT_ANSWER_TOKEN_BUDGET)


def correct_known_jnnce_expansion(answer: str) -> str:
    """Correct a known hallucinated expansion without changing other wording."""
    return INCORRECT_JNNCE_EXPANSION.sub(
        "Jawaharlal Nehru National College of Engineering", answer
    )


def is_casual_message(question: str) -> bool:
    """Let common social turns bypass retrieval, regardless of prior topic."""
    normalised = re.sub(r"[^a-z0-9? ]+", " ", question.lower()).strip()
    return any(re.match(pattern, normalised) for pattern in GREETING_PATTERNS)


def casual_reply(question: str) -> str | None:
    """Keep simple greetings and acknowledgements brief and predictable."""
    normalised = re.sub(r"[^a-z0-9 ]+", " ", question.casefold())
    normalised = re.sub(r"\s+", " ", normalised).strip()
    greetings = {"hi", "hello", "hey", "good morning", "good afternoon", "good evening", "namaste"}
    if normalised in greetings:
        greeting = "Namaste" if normalised == "namaste" else "Hello"
        return f"{greeting}! How can I help?"
    if any(
        normalised in {f"{greeting} how are you", f"{greeting} how are you doing"}
        for greeting in greetings
    ):
        return "Hello! I'm here and ready to help. What can I do for you?"
    if normalised in {"how are you", "how are you doing"}:
        return "I'm here and ready to help. What can I do for you?"
    if normalised in {"thanks", "thank you", "thx", "ok thanks", "okay thanks"}:
        return "You're welcome!"
    return None


def identity_answer(
    question: str,
    history: list[dict[str, str]],
) -> str | None:
    """Answer clear assistant-identity questions without relying on model behavior."""
    normalised = re.sub(r"[^a-z0-9 ]+", " ", question.casefold()).strip()
    normalised = re.sub(r"\s+", " ", normalised)
    name_questions = {
        "what is your name",
        "whats your name",
        "tell me your name",
        "your name",
    }
    if normalised in name_questions:
        return "I'm Neo, your JNNCE Campus Assistant."

    introduction_questions = {"who are you", "what are you", "introduce yourself"}
    if normalised in introduction_questions:
        return (
            "I'm Neo, your JNNCE Campus Assistant. I can help with JNNCE information "
            "such as admissions, departments, courses, and campus facilities. "
            "How can I help you today?"
        )

    if normalised in {"are you an ai", "are you ai"}:
        return (
            "I'm Neo, your JNNCE Campus Assistant—an AI assistant for JNNCE. "
            "I can help with admissions, departments, courses, and campus facilities."
        )

    brand_question = re.fullmatch(
        r"(?:are you|r u) (?:really |actually )?(?:chat ?gpt|openai|claude|gemini|perplexity|copilot|gpt(?: [0-9a-z.]+)?)",
        normalised,
    )
    if brand_question:
        return (
            "No, I'm Neo, your JNNCE Campus Assistant. I can help with JNNCE "
            "information such as admissions, departments, courses, and campus facilities."
        )

    correction = normalised in {"you are not", "you re not", "no you are not", "no you re not"}
    last_assistant_answer = next(
        (
            turn.get("content", "").casefold()
            for turn in reversed(history)
            if turn.get("role") == "assistant" and turn.get("content", "").strip()
        ),
        "",
    )
    if correction and "chatgpt" in last_assistant_answer:
        return "That's right—I'm Neo, your JNNCE Campus Assistant, not ChatGPT."
    return None


def has_relevant_context(question: str, results: list[dict[str, Any]]) -> bool:
    """Use retrieval confidence and question/content overlap, not a topic word list."""
    if not results:
        return False
    candidates = sorted(
        results,
        key=lambda result: float(result.get("semantic_score", 0.0)),
        reverse=True,
    )
    best = candidates[0]
    semantic_score = float(best.get("semantic_score", 0.0))
    if semantic_score >= MIN_ROUTING_SEMANTIC_SCORE:
        return True
    return (
        any(
            float(candidate.get("semantic_score", 0.0)) >= 0.20
            and semantic_search.exact_query_term_coverage(question, candidate["data"]) >= 0.25
            for candidate in candidates
        )
    )


def is_admissions_fee_query(query: str) -> bool:
    """Recognize college-admission fee questions that need current fee records."""
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    if not terms & {"fee", "fees", "tuition", "cost", "costs", "payable"}:
        return False
    # Preserve separate retrieval for other fee domains and payment instructions.
    if terms & {"hostel", "transport", "library", "phd", "mtech", "research", "exam", "examination", "scholarship", "event", "workshop", "pay", "payment", "bank", "challan", "application", "deadline", "submit"}:
        return False
    return True


def curated_admissions_fee_records(
    query: str,
    metadata: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Prefer reviewed current admission-fee summaries over malformed scraped tables."""
    if not is_admissions_fee_query(query):
        return []
    terms = set(re.findall(r"[a-z0-9]+", query.lower()))
    current_records = [
        item for item in metadata
        if item.get("source_type") == "official_student_parent_current"
        and item.get("fact_type") in {"fees", "postgraduate_admissions"}
    ]
    postgraduate_terms = {"pg", "postgraduate", "mba", "mca", "pgcet"}
    undergraduate_terms = {
        "ug", "undergraduate", "be", "cet", "comedk", "lateral", "engineering",
        "cse", "eee", "ece", "ise", "ete", "aiml", "rai", "civil", "mechanical",
    }
    wants_pg = bool(terms & postgraduate_terms)
    wants_ug = bool(terms & undergraduate_terms)
    if wants_pg and not wants_ug:
        return [item for item in current_records if item.get("fact_type") == "postgraduate_admissions"]
    if wants_ug and not wants_pg:
        return [item for item in current_records if item.get("fact_type") == "fees"]
    return [
        item for item in current_records
        if item.get("fact_type") in {"fees", "postgraduate_admissions"}
    ]


def select_context(
    results: list[dict[str, Any]],
    query: str = "",
    metadata: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Select a small, diverse, high-quality context from hybrid retrieval."""
    source_metadata = metadata or [result["data"] for result in results]
    current_fee_records = curated_admissions_fee_records(query, source_metadata) if query else []
    if current_fee_records:
        return current_fee_records
    current_ug_programme_records = curated_ug_programme_records(query, source_metadata) if query else []
    if current_ug_programme_records:
        return current_ug_programme_records
    if not results:
        return []
    roster_indices = semantic_search.requested_person_record_indices(
        query, source_metadata
    ) if query else []
    roster_ids = {source_metadata[index].get("id") for index in roster_indices}
    context_limit = max(MAX_CONTEXT_CHUNKS, len(roster_ids))
    per_source_limit = max(MAX_CHUNKS_PER_SOURCE, len(roster_ids))

    top_score = results[0]["score"]
    selected: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    total_characters = 0

    for result in results:
        item = result["data"]
        is_roster_person = item.get("id") in roster_ids
        semantic_score = result.get("semantic_score", 0.0)
        # Keep the leading result, but reject weak tail candidates. Hybrid
        # scores vary by query, hence the relative score guard as well.
        if not is_roster_person and ((not selected and semantic_score < MIN_SEMANTIC_SCORE) or (selected and (
            semantic_score < MIN_SEMANTIC_SCORE
            or result["score"] < top_score * 0.62
        ))):
            continue
        if source_counts.get(item["source"], 0) >= per_source_limit:
            continue
        item_has_strong_fact_match = semantic_search.fact_type_match_score(query, item) >= 0.8
        duplicate = not item_has_strong_fact_match and any(
            not (
                item.get("staff_group")
                and chosen.get("staff_group") == item.get("staff_group")
                and chosen.get("person_name")
                and item.get("person_name")
                and chosen.get("person_name") != item.get("person_name")
            )
            and is_near_duplicate(item["content"], chosen["content"])
            for chosen in selected
        )
        if duplicate:
            continue
        if total_characters + len(item["content"]) > MAX_CONTEXT_CHARACTERS and selected:
            continue

        selected.append(item)
        source_counts[item["source"]] = source_counts.get(item["source"], 0) + 1
        total_characters += len(item["content"])
        if len(selected) >= context_limit:
            break
    return selected


class JNNCERAGPipeline:
    """Existing JNNCE hybrid retrieval with cloud-based answer generation."""

    def __init__(self, llm_client: GroqLLMClient | None = None):
        self.index = None
        self.metadata = None
        self.embedding_model = None
        self.llm_client = llm_client or GroqLLMClient()

    def _ensure_knowledge_base(self) -> None:
        if self.index is None:
            self.index, self.metadata, self.embedding_model = semantic_search.load_data()

    def _generate(
        self,
        question: str,
        messages: list[dict[str, str]],
        *,
        temperature: float | None = None,
    ) -> Generation:
        config = getattr(self.llm_client, "config", None)
        configured_limit = getattr(config, "max_tokens", 300)
        options: dict[str, Any] = {
            "max_tokens": response_token_budget(question, configured_limit),
        }
        if temperature is not None:
            options["temperature"] = temperature
        generation = self.llm_client.generate(messages, **options)
        corrected = correct_known_jnnce_expansion(generation.text)
        return replace(generation, text=corrected) if corrected != generation.text else generation

    def answer(
        self,
        question: str,
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResult:
        question = question.strip()
        if not question:
            raise ValueError("Please enter a question.")

        conversation = history or []
        fixed_identity = identity_answer(question, conversation)
        if fixed_identity:
            return AnswerResult(
                answer=fixed_identity,
                sources=[],
                source_details=[],
                selected_chunks=[],
                retrieved_chunks=[],
                generation=None,
            )
        brief_reply = casual_reply(question)
        if brief_reply:
            return AnswerResult(
                answer=brief_reply,
                sources=[],
                source_details=[],
                selected_chunks=[],
                retrieved_chunks=[],
                generation=None,
            )
        if is_casual_message(question):
            generation = self._generate(
                question,
                build_general_messages(question, conversation),
                temperature=0.4,
            )
            return AnswerResult(
                answer=generation.text,
                sources=[],
                source_details=[],
                selected_chunks=[],
                retrieved_chunks=[],
                generation=generation,
            )

        self._ensure_knowledge_base()
        retrieval_question = question
        if len(question.split()) <= 8 and conversation:
            previous_user_question = next(
                (
                    turn.get("content", "").strip()
                    for turn in reversed(conversation[-6:])
                    if turn.get("role") == "user" and turn.get("content", "").strip()
                ),
                "",
            )
            if previous_user_question:
                retrieval_question = f"{previous_user_question} {question}"

        retrieved = semantic_search.search(
            retrieval_question,
            self.index,
            self.metadata,
            self.embedding_model,
        )
        selected = select_context(retrieved, retrieval_question, self.metadata)
        curated_fee_grounding = (
            is_admissions_fee_query(retrieval_question)
            and any(
                item.get("source_type") == "official_student_parent_current"
                and item.get("fact_type") in {"fees", "postgraduate_admissions"}
                for item in selected
            )
        )
        curated_programme_grounding = any(
            item.get("id") == "student_parent_2026_ug_programmes"
            and item.get("source_type") == "official_student_parent_current"
            for item in selected
        )
        if not selected or not (
            curated_fee_grounding
            or curated_programme_grounding
            or has_relevant_context(retrieval_question, retrieved)
        ):
            generation = self._generate(
                question,
                build_general_messages(question, conversation),
                temperature=0.4,
            )
            return AnswerResult(
                answer=generation.text,
                sources=[],
                source_details=[],
                selected_chunks=[],
                retrieved_chunks=retrieved,
                generation=generation,
            )

        generation = self._generate(
            question,
            build_messages(question, selected, conversation),
        )
        source_details = source_details_for_chunks(selected, self.metadata, retrieval_question)
        sources = [source["url"] for source in source_details]
        return AnswerResult(
            answer=generation.text,
            sources=sources,
            source_details=source_details,
            selected_chunks=selected,
            retrieved_chunks=retrieved,
            generation=generation,
        )
