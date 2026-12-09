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
        http_urls = [
            url for url in urls
            if isinstance(url, str) and url.startswith(("https://", "http://"))
        ]
        if not http_urls and chunk.get("source_type") == "user_supplied_project_record":
            source_label = str(chunk.get("source_label") or chunk.get("source") or "Project information supplied by the user")
            local_key = f"local:{source_label}:{chunk.get('title', '')}"
            if local_key not in seen:
                seen.add(local_key)
                detail: dict[str, Any] = {
                    "url": None,
                    "title": str(chunk.get("title") or "NeoByte project information"),
                    "domain": "",
                    "source_label": source_label,
                    "status": "provided",
                }
                excerpt = _evidence_excerpt(chunk.get("content"), query)
                if excerpt:
                    detail["excerpt"] = excerpt
                details.append(detail)
            continue
        for url_index, url in enumerate(http_urls):
            key = _source_key(url)
            if key in seen:
                continue
            seen.add(key)
            page = page_by_url.get(key, chunk)
            parsed = urlsplit(url)
            detail: dict[str, Any] = {
                "url": url,
                "title": str(page.get("title") or chunk.get("title") or "JNNCE source"),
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


def latest_exchange(history: list[dict[str, str]]) -> list[dict[str, str]]:
    """Return only the latest user turn and its assistant response(s)."""
    last_user_index = next(
        (index for index in range(len(history) - 1, -1, -1) if history[index].get("role") == "user"),
        None,
    )
    if last_user_index is None:
        return []
    return history[last_user_index:][-4:]


def is_standalone_plural_they_question(text: str) -> bool:
    """Keep clearly self-contained general "how do they..." questions new-topic."""
    if not re.match(r"^(?:how|why)\b", text):
        return False
    return bool(re.search(
        r"\bthey\s+(?:(?:do|does|did|can|could|will|would|should|are|were|have|had)\s+)?"
        r"(?:make|build|create|cook|prepare|calculate|measure|design|develop|invent|"
        r"discover|manufacture|construct|grow|produce|perform|generate|form|extract|"
        r"treat|mix|code|program|write|repair|install|operate|work\s+(?:on|with|in))\s+"
        r"(?:a|an|the)?\s*[a-z][a-z-]+\b",
        text,
    ))


def needs_conversation_context(
    question: str,
    recent_exchange: list[dict[str, str]] | None = None,
) -> bool:
    """Use history only for a clear reference or answer to a pending clarification."""
    text = re.sub(r"\s+", " ", question.casefold()).strip()
    if not text:
        return False
    if re.fullmatch(r"(?:no\s+)?you\s+(?:are|re)\s+not[?.! ]*", text):
        return True

    person_reference = bool(re.search(
        r"\b(he|him|his|she|her|hers|they|them|their|theirs)\b", text
    ))
    if person_reference:
        # Generic "they" questions with their own concrete topic do not need
        # the previous chat (for example, "How do they make concrete?").
        # A "what do they use?" question stays contextual because its object
        # may be supplied by the prior answer.
        if is_standalone_plural_they_question(text) and not re.search(
            r"\b(he|him|his|she|her|hers|them|their|theirs)\b", text
        ):
            return False
        return True

    # These forms commonly add a facet to the previous answer even when the
    # user supplies a new noun ("and the fees?", "what about hostels?").
    continuation = re.match(
        r"^(?:and|also|then|what about|how about|what else|anything else|"
        r"anything more|more|why|how so|in that case|what do you mean by)\b",
        text,
    )
    if continuation:
        return bool(recent_exchange)

    has_reference = bool(re.search(
        r"\b(it|its|this|that|these|those|there|same|one|ones)\b", text
    ))
    if has_reference:
        if re.search(r"\b(this|that|these|those)\s+[a-z0-9]+\b", text):
            return False
        return len(text.split()) <= 8 or bool(re.search(
            r"\b(more|else|again|same|what does|what is|what about|how about)\b", text
        ))

    short_follow_up = bool(re.fullmatch(
        r"(?:how much|how many|when|where|why|how|what|who|which(?: one| ones)?)[?.! ]*",
        text,
    ))
    if short_follow_up and recent_exchange:
        return True

    # A short reply can answer Neo's clarification question (such as choosing
    # CET after being asked for an entry route). Use only the latest exchange.
    words = re.findall(r"[a-z0-9]+", text)
    if len(words) <= 4 and recent_exchange:
        last_assistant = next(
            (turn.get("content", "").strip() for turn in reversed(recent_exchange)
             if turn.get("role") == "assistant" and turn.get("content", "").strip()),
            "",
        )
        if last_assistant.endswith("?") or re.search(
            r"\b(which|what|choose|select|specify|clarify|tell me|please provide)\b",
            last_assistant.casefold(),
        ):
            return True
    return False


def is_jnnce_information_question(
    question: str,
    metadata: list[dict[str, Any]],
) -> bool:
    """Route campus questions to retrieval and keep unrelated general chat isolated."""
    text = re.sub(r"\s+", " ", question.casefold()).strip()
    has_explicit_jnnce_cue = bool(re.search(
        r"\b(jnnce|jawaharlal nehru|shivamogga|eee|cse|ece|ise|ete|aiml|rai|mba|mca|pgcet)\b",
        text,
    ))
    if not has_explicit_jnnce_cue and re.search(
        r"^(?:what is|what are|define|meaning of|explain)\s+(?:an?\s+)?"
        r"(?:college|campus|admissions?|fees?|departments?|faculty|faculties|professors?|teachers?|lecturers?|"
        r"placements?|intake|hostels?|scholarships?|laboratory|laboratories|labs?)\b",
        text,
    ):
        return False
    institutional_terms = re.compile(
        r"\b(jnnce|college|campus|admission|admissions|cet|comedk|fee|fees|tuition|"
        r"hostel|department|faculty|faculties|hod|principal|lecturer|professor|teacher|"
        r"placement|placements|intake|sanctioned|student strength|students in|"
        r"laboratory|laboratories|labs?|facilities|scholarship|registrar|office|"
        r"eee|cse|ece|ise|ete|aiml|rai|mba|mca|pgcet)\b"
    )
    if institutional_terms.search(text):
        return True

    project_terms = re.compile(
        r"\b(neobyte|project (?:details|overview|summary|guide|team|creator|member)|campus assistant)\b"
    )
    if project_terms.search(text):
        return True
    if is_neobyte_creator_query(text):
        return True
    if re.search(r"\b(what|which)\b.{0,30}\b(courses?|programmes?|programs?)\b.{0,30}\b(offered|available)\b", text):
        return True

    normalized_question = semantic_search.normalize_name_text(text)
    for item in metadata:
        if not item.get("person_name"):
            continue
        names = [item.get("person_name"), *item.get("query_aliases", [])]
        for name in names:
            normalized_name = semantic_search.normalize_name_text(name)
            if len(normalized_name) >= 5 and normalized_name in normalized_question:
                return True
    return False


def is_neobyte_creator_query(question: str) -> bool:
    """Recognize creator questions about NeoByte without hijacking other products."""
    text = re.sub(r"\s+", " ", question.casefold()).strip()
    creator_intent = bool(re.search(
        r"\b(creator|creators|developer|developers|created|built|made)\b", text
    ))
    if not creator_intent:
        return False
    target_match = re.search(
        r"\b(?:of|for|created|built|made)\s+"
        r"(?:(?:the|this|our|your)\s+)?([a-z][a-z0-9_-]*)",
        text,
    )
    external_target = bool(
        target_match
        and target_match.group(1) not in {
            "neobyte", "project", "you", "me", "this", "that", "it", "neo",
            "campus", "assistant", "ours", "yours",
        }
    ) or bool(re.search(
        r"\b(company|model|foundation model|language model|provider|llm|chatgpt|"
        r"openai|claude|gemini|perplexity|grok|copilot)\b",
        text,
    ))
    if external_target:
        return False
    explicit_product = bool(re.search(
        r"\b(neobyte|this project|the project|our project|project details|project overview|"
        r"project summary|campus assistant|this|you|your|our)\b",
        text,
    ))
    if explicit_product:
        return True
    return bool(re.search(r"\b(creator|creators|developer|developers)\b", text))


def unresolved_reference_reply(
    question: str,
    history: list[dict[str, str]],
    metadata: list[dict[str, Any]],
) -> str | None:
    """Ask for the missing referent instead of guessing from unrelated records."""
    text = re.sub(r"\s+", " ", question.casefold()).strip()
    person_pronoun = re.search(r"\b(he|him|his|she|her|hers|they|them|their|theirs)\b", text)
    generic_they_question = is_standalone_plural_they_question(text) and not re.search(
        r"\b(he|him|his|she|her|hers|them|their|theirs)\b", text
    )
    if generic_they_question:
        person_pronoun = None
    object_reference = bool(re.search(r"\b(it|its|this|that|these|those|there|same|one|ones)\b", text))
    minimal_follow_up = bool(re.fullmatch(
        r"(?:and|then|why|how|what|more|else|what else|anything else|anything more)[?.! ]*",
        text,
    ))
    if not person_pronoun and not minimal_follow_up and not object_reference:
        return None

    exchange = latest_exchange(history)
    history_text = " ".join(
        str(turn.get("content", ""))
        for turn in exchange
        if turn.get("role") in {"user", "assistant"}
    )
    if person_pronoun:
        normalized_history = semantic_search.normalise_text(history_text)
        matched_people: set[str] = set()
        for item in metadata:
            person_name = str(item.get("person_name") or "").strip()
            aliases = [person_name, *item.get("query_aliases", [])] if person_name else []
            if item.get("fact_type") == "project_overview":
                aliases.extend(["Ajjanna N. G.", "N.G. Ajjanna", "Ajjanna"])
            for alias in aliases:
                alias_text = semantic_search.normalise_text(alias)
                if len(alias_text) >= 4 and re.search(
                    rf"(?<![a-z0-9]){re.escape(alias_text)}(?![a-z0-9])",
                    normalized_history,
                ):
                    matched_people.add(person_name or "Prof. Ajjanna N. G.")
                    break
        if len(matched_people) > 1:
            return "Which person are you referring to?"
        if not matched_people:
            last_assistant = next(
                (
                    str(turn.get("content", "")).casefold()
                    for turn in reversed(exchange)
                    if turn.get("role") == "assistant" and turn.get("content", "").strip()
                ),
                "",
            )
            if not exchange or re.search(r"\b(which person|who are you referring to|which one do you mean)\b", last_assistant):
                return "Which person are you referring to?"

    if object_reference and not history and not re.search(
        r"\b(this|that|these|those)\s+[a-z0-9]+\b", text
    ):
        return "What are you referring to?"

    if minimal_follow_up and not history:
        return "What topic would you like me to continue with?"
    return None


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


def ambiguous_aftab_answer(
    question: str,
    history: list[dict[str, str]],
) -> str | None:
    """Ask which Aftab is meant when the current turn/history does not resolve it."""
    if not re.search(r"\baftab\b", question, re.IGNORECASE):
        return None
    if re.search(r"\bsayed\s+aftab(?:\s+ahamed)?\b", question, re.IGNORECASE):
        return None

    related_history = [
        turn.get("content", "")
        for turn in history
        if re.search(r"\baftab\b", turn.get("content", ""), re.IGNORECASE)
    ]
    text = " ".join([question, *related_history]).casefold()
    creator_context = bool(re.search(
        r"\b(syed|creator|creators|created|built|project|neobyte|team|usn)\b", text
    ))
    faculty_context = bool(re.search(
        r"\b(lecturer|teacher|faculty|professor|staff|department|instructor|ise)\b", text
    ))
    if creator_context != faculty_context:
        return None
    return (
        "Do you mean Syed Aftab, a NeoByte creator, or Sayed Aftab Ahamed, "
        "a JNNCE ISE faculty member?"
    )


def has_relevant_context(question: str, results: list[dict[str, Any]]) -> bool:
    """Require topical support; semantic similarity alone is not evidence."""
    if not results:
        return False
    return any(retrieval_item_matches_question(question, candidate) for candidate in results)


def retrieval_item_matches_question(question: str, result: dict[str, Any]) -> bool:
    """Check that a candidate matches the question beyond broad semantic similarity."""
    item = result.get("data") or {}
    semantic_score = float(result.get("semantic_score", 0.0))
    coverage = semantic_search.exact_query_term_coverage(question, item)
    alias_score = semantic_search.query_alias_match_score(question, item)
    fact_score = semantic_search.fact_type_match_score(question, item)
    phrase_score = semantic_search.phrase_match_score(question, item)
    if fact_score < 0:
        return False
    return (
        alias_score >= 0.75
        or fact_score >= 0.8
        or (semantic_score >= MIN_SEMANTIC_SCORE and coverage >= 0.25)
        or (semantic_score >= MIN_ROUTING_SEMANTIC_SCORE and coverage >= 0.15)
        or (semantic_score >= MIN_SEMANTIC_SCORE and phrase_score >= 0.85)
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

    top_score: float | None = None
    selected: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    total_characters = 0

    for result in results:
        item = result["data"]
        is_roster_person = item.get("id") in roster_ids
        semantic_score = result.get("semantic_score", 0.0)
        if query and not is_roster_person and not retrieval_item_matches_question(query, result):
            continue
        if top_score is None:
            top_score = float(result["score"])
        # Keep the leading result, but reject weak tail candidates. Hybrid
        # scores vary by query, hence the relative score guard as well.
        if not is_roster_person and ((not selected and semantic_score < MIN_SEMANTIC_SCORE) or (selected and top_score is not None and (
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


def prioritize_project_records(
    question: str,
    selected: list[dict[str, Any]],
    metadata: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep project-team and placement evidence scoped to the person or task asked about."""
    project_records = [
        item for item in metadata
        if item.get("source_type") == "user_supplied_project_record"
    ]
    if not project_records:
        return selected

    question_text = re.sub(r"\s+", " ", question.casefold()).strip()
    normalized_question = semantic_search.normalise_text(question_text)
    creator_records = [item for item in project_records if item.get("fact_type") == "project_creator"]
    target_creator = None
    for record in creator_records:
        aliases = [record.get("person_name", ""), *record.get("query_aliases", [])]
        for alias in aliases:
            alias_text = semantic_search.normalise_text(alias)
            if alias_text and re.search(
                rf"(?<![a-z0-9]){re.escape(alias_text)}(?![a-z0-9])",
                normalized_question,
            ):
                target_creator = record
                break
        if target_creator:
            break

    placement = next(
        (item for item in project_records if item.get("fact_type") == "placement"),
        None,
    )
    roster = next(
        (item for item in project_records if item.get("fact_type") == "project_overview"),
        None,
    )
    requests_placement_info = bool(re.search(
        r"\b(placement|placements|placed|intern|internship|ppo|stipend|selection)\b",
        question_text,
    ))
    asks_about_ti = bool(re.search(r"\btexas instruments\b", question_text)) or (
        requests_placement_info and bool(re.search(r"\bti\b", question_text))
    )
    asks_about_eee_placements = requests_placement_info and bool(re.search(
        r"\b(eee|electrical(?: and| &) electronics|department)\b", question_text
    ))
    asks_specific_placement_fact = bool(re.search(r"\b(ppo|stipend)\b", question_text))
    asks_about_neobyte = bool(re.search(
        r"\b(neobyte|this project|the project|our project|project details|project overview|"
        r"project summary|campus assistant|you|your|our)\b",
        question_text,
    ))
    asks_creator_list = is_neobyte_creator_query(question_text) or (
        asks_about_neobyte
        and bool(re.search(r"\b(team|member|members)\b", question_text))
    )
    asks_project_summary = asks_about_neobyte and bool(re.search(
        r"\b(about|what|details|overview|summary|describe|description|purpose|feature|features|function|functions|does|do)\b",
        question_text,
    ))

    if target_creator:
        if target_creator.get("person_name") == "Syed Sahil N" and placement:
            return [target_creator, placement]
        return [target_creator]
    if (asks_about_ti or asks_about_eee_placements or asks_specific_placement_fact) and placement:
        sahil = next(
            (item for item in creator_records if item.get("person_name") == "Syed Sahil N"),
            None,
        )
        return [item for item in (placement, sahil) if item is not None]
    if asks_creator_list and roster:
        return [roster]
    if asks_project_summary and roster:
        return [roster]

    # Project-team records must never leak into an unrelated JNNCE or general
    # answer merely because their embeddings happen to rank highly.
    project_record_ids = {item.get("id") for item in project_records}
    return [item for item in selected if item.get("id") not in project_record_ids]


def project_creator_group_follow_up(
    question: str,
    history: list[dict[str, str]],
    metadata: list[dict[str, Any]],
) -> tuple[str, dict[str, Any]] | None:
    """Answer group questions about the creator roster without picking one person."""
    text = re.sub(r"\s+", " ", question.casefold()).strip()
    if not re.search(r"\b(they|them|their|those|these)\b", text):
        return None
    if not re.search(
        r"\b(batch|year|from|where|college|university|department|branch|study|studied)\b",
        text,
    ):
        return None

    exchange = latest_exchange(history)
    previous_user_question = next(
        (turn.get("content", "") for turn in exchange if turn.get("role") == "user"),
        "",
    )
    exchange_text = " ".join(
        str(turn.get("content", ""))
        for turn in exchange
        if turn.get("role") in {"user", "assistant"}
    )
    is_creator_group = is_neobyte_creator_query(previous_user_question) or bool(
        re.search(r"\bneobyte\b.{0,50}\b(creators|created by|creator team)\b", exchange_text, re.I)
        or re.search(r"\b(creators|creator team)\b.{0,50}\bneobyte\b", exchange_text, re.I)
    )
    if not is_creator_group:
        return None

    overview = next(
        (
            item for item in metadata
            if item.get("source_type") == "user_supplied_project_record"
            and item.get("fact_type") == "project_overview"
            and item.get("creators")
        ),
        None,
    )
    if not overview:
        return None

    batch = str(overview.get("batch") or "").strip()
    department = str(overview.get("department_display") or "").strip()
    if batch and department:
        code, separator, name = department.partition("—")
        department_label = (
            f"{code.strip()} ({name.strip()})" if separator else department
        )
        answer = f"The NeoByte creators are from JNNCE’s {department_label} department, Batch {batch}."
    elif batch:
        answer = f"The NeoByte creators are from Batch {batch}."
    elif department:
        answer = f"The NeoByte creators are from JNNCE’s {department} department."
    else:
        answer = "The available NeoByte project record does not give the creators’ batch or department."
    return answer, overview


def exact_official_person_record(
    question: str,
    metadata: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Prefer an exact named-person record over semantically similar staff pages."""
    query = semantic_search.normalize_name_text(question)
    candidates: list[tuple[int, int, dict[str, Any]]] = []
    source_priority = {
        "curated_department_board": 3,
        "official_department_page": 2,
        "official_institution_page": 1,
    }
    for item in metadata:
        name = str(item.get("person_name") or "").strip()
        if not name or item.get("source_type") not in source_priority:
            continue
        normalized_name = semantic_search.normalize_name_text(name)
        if len(normalized_name) < 5 or normalized_name not in query:
            continue
        candidates.append((source_priority[item["source_type"]], len(normalized_name), item))
    if not candidates:
        return None
    candidates.sort(key=lambda candidate: (candidate[0], candidate[1]), reverse=True)
    return candidates[0][2]


def asks_about_neobyte_guide(
    question: str,
    metadata: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Resolve questions about who guided NeoByte from the supplied project record."""
    question_text = re.sub(r"\s+", " ", question.casefold()).strip()
    if not re.search(r"\b(guide|guided|guidance|supervisor|supervised|mentor|mentored)\b", question_text):
        return None

    project_context = bool(re.search(
        r"\b(neobyte|campus assistant|this project|the project|our project)\b",
        question_text,
    ))
    # "Can you guide me with my resume?" is a general request for help, not
    # a question about NeoByte's academic guide. Require an explicit link
    # between the assistant and its creation/guide before using that record.
    assistant_reference = bool(re.search(
        r"\b(?:your|neo(?:byte)?'s)\s+(?:project\s+)?(?:creation|development|guide)\b"
        r"|\b(?:guided|mentored|supervised)\s+(?:you|neo(?:byte)?)\b"
        r"|\bwho\s+(?:is|was)\s+your\s+(?:project\s+)?guide\b",
        question_text,
    ))
    for item in metadata:
        if item.get("source_type") != "user_supplied_project_record" or item.get("fact_type") != "project_overview":
            continue
        guide = str(item.get("guide") or "").strip()
        aliases = [guide, "Ajjanna N. G.", "N. G. Ajjanna", "N.G. Ajjanna", "Ajjanna"]
        normalized_question = semantic_search.normalise_text(question_text)
        mentions_guide = any(
            (alias_text := semantic_search.normalise_text(alias))
            and re.search(rf"(?<![a-z0-9]){re.escape(alias_text)}(?![a-z0-9])", normalized_question)
            for alias in aliases
        )
        if guide and (project_context or assistant_reference or mentions_guide):
            return item
    return None


def neobyte_guide_follow_up_record(
    question: str,
    history: list[dict[str, str]],
    metadata: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Attach the project-guide fact to clear follow-ups about that person."""
    question_text = re.sub(r"\s+", " ", question.casefold()).strip()
    minimal_follow_up = bool(re.fullmatch(r"(?:and|what else|anything else|anything more|more|else)[?.! ]*", question_text))
    person_follow_up = (
        bool(re.search(r"\b(he|him|his|she|her|they|them|their)\b", question_text))
        and bool(re.search(r"\b(more|else|done|work|achiev(?:e|ed|ement|ements)|contribut(?:e|ed|ions))\b", question_text))
    )
    if not (minimal_follow_up or person_follow_up):
        return None

    recent_context = " ".join(
        str(turn.get("content", ""))
        for turn in latest_exchange(history)
        if turn.get("role") in {"user", "assistant"}
    )
    normalized_context = semantic_search.normalise_text(recent_context)
    discussed_guide_relationship = (
        bool(re.search(r"\b(?:neobyte|campus assistant|this project|the project)\b", recent_context, re.I))
        and bool(re.search(
            r"\b(?:guide|guided|guidance|supervisor|supervised|mentor|mentored)\b",
            recent_context,
            re.I,
        ))
    )
    if not discussed_guide_relationship:
        return None
    for item in metadata:
        if item.get("source_type") != "user_supplied_project_record" or item.get("fact_type") != "project_overview":
            continue
        guide = str(item.get("guide") or "").strip()
        aliases = [guide, "Ajjanna N. G.", "N. G. Ajjanna", "N.G. Ajjanna", "Ajjanna"]
        if guide and any(
            (alias_text := semantic_search.normalise_text(alias))
            and re.search(rf"(?<![a-z0-9]){re.escape(alias_text)}(?![a-z0-9])", normalized_context)
            for alias in aliases
        ):
            return item
    return None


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
        recent_exchange = latest_exchange(conversation)
        context_history = (
            recent_exchange
            if needs_conversation_context(question, recent_exchange)
            else []
        )
        ambiguous_person = ambiguous_aftab_answer(question, context_history)
        if ambiguous_person:
            return AnswerResult(
                answer=ambiguous_person,
                sources=[],
                source_details=[],
                selected_chunks=[],
                retrieved_chunks=[],
                generation=None,
            )
        fixed_identity = identity_answer(question, context_history)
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
                build_general_messages(question, context_history),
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
        if context_history:
            previous_user_question = next(
                (
                    turn.get("content", "").strip()
                    for turn in reversed(context_history)
                    if turn.get("role") == "user" and turn.get("content", "").strip()
                ),
                "",
            )
            if previous_user_question:
                retrieval_question = f"{previous_user_question} {question}"

        guide_record = asks_about_neobyte_guide(retrieval_question, self.metadata)
        if guide_record:
            guide = str(guide_record.get("guide") or "the project guide").strip()
            asks_who = bool(re.search(r"\b(who|name|which person|he|him|his|she|her)\b", question.casefold()))
            answer = (
                f"NeoByte’s project guide is {guide}."
                if asks_who
                else f"Yes. NeoByte’s project information lists {guide} as its project guide."
            )
            selected = [guide_record]
            source_details = source_details_for_chunks(selected, self.metadata, retrieval_question)
            return AnswerResult(
                answer=answer,
                sources=[source["url"] for source in source_details if source.get("url")],
                source_details=source_details,
                selected_chunks=selected,
                retrieved_chunks=[],
                generation=None,
            )

        guide_follow_up = neobyte_guide_follow_up_record(question, context_history, self.metadata)
        if guide_follow_up:
            guide = str(guide_follow_up.get("guide") or "the project guide").strip()
            asks_about_work = bool(re.search(
                r"\b(done|work|achiev(?:e|ed|ement|ements)|contribut(?:e|ed|ions))\b",
                question.casefold(),
            ))
            already_shared_guide = any(
                turn.get("role") == "assistant"
                and re.search(r"\bproject guide\b", turn.get("content", ""), re.IGNORECASE)
                for turn in context_history[-4:]
            )
            answer = (
                f"The NeoByte project information lists {guide} as the project guide, "
                "but it does not describe specific contributions or achievements."
                if asks_about_work
                else (
                    "That’s all the additional verified information available: the project record lists him as NeoByte’s guide, but does not describe further contributions or achievements."
                    if already_shared_guide
                    else f"Alongside his EEE faculty role, NeoByte’s project information lists {guide} as its project guide. I don’t have other verified biographical details in the available records."
                )
            )
            selected = [guide_follow_up]
            source_details = source_details_for_chunks(selected, self.metadata, retrieval_question)
            return AnswerResult(
                answer=answer,
                sources=[source["url"] for source in source_details if source.get("url")],
                source_details=source_details,
                selected_chunks=selected,
                retrieved_chunks=[],
                generation=None,
            )

        creator_group_follow_up = project_creator_group_follow_up(
            question, context_history, self.metadata
        )
        if creator_group_follow_up:
            answer, record = creator_group_follow_up
            selected = [record]
            source_details = source_details_for_chunks(selected, self.metadata, question)
            return AnswerResult(
                answer=answer,
                sources=[source["url"] for source in source_details if source.get("url")],
                source_details=source_details,
                selected_chunks=selected,
                retrieved_chunks=[],
                generation=None,
            )

        clarification = unresolved_reference_reply(question, context_history, self.metadata)
        if clarification:
            return AnswerResult(
                answer=clarification,
                sources=[],
                source_details=[],
                selected_chunks=[],
                retrieved_chunks=[],
                generation=None,
            )

        if not is_jnnce_information_question(retrieval_question, self.metadata):
            generation = self._generate(
                question,
                build_general_messages(question, context_history),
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

        named_person_record = exact_official_person_record(retrieval_question, self.metadata)
        if named_person_record:
            selected = [named_person_record]
            generation = self._generate(
                question,
                build_messages(question, selected, context_history),
            )
            source_details = source_details_for_chunks(
                selected, self.metadata, retrieval_question
            )
            return AnswerResult(
                answer=generation.text,
                sources=[source["url"] for source in source_details if source.get("url")],
                source_details=source_details,
                selected_chunks=selected,
                retrieved_chunks=[],
                generation=generation,
            )

        retrieved = semantic_search.search(
            retrieval_question,
            self.index,
            self.metadata,
            self.embedding_model,
        )
        selected = select_context(retrieved, retrieval_question, self.metadata)
        selected = prioritize_project_records(retrieval_question, selected, self.metadata)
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
        curated_project_grounding = any(
            item.get("source_type") == "user_supplied_project_record"
            for item in selected
        )
        if not selected or not (
            curated_fee_grounding
            or curated_programme_grounding
            or curated_project_grounding
            or has_relevant_context(retrieval_question, retrieved)
        ):
            return AnswerResult(
                answer="I couldn’t find a reliable answer to that in the available JNNCE sources.",
                sources=[],
                source_details=[],
                selected_chunks=[],
                retrieved_chunks=retrieved,
                generation=None,
            )

        generation = self._generate(
            question,
            build_messages(question, selected, context_history),
        )
        source_details = source_details_for_chunks(selected, self.metadata, retrieval_question)
        sources = [source["url"] for source in source_details if source.get("url")]
        return AnswerResult(
            answer=generation.text,
            sources=sources,
            source_details=source_details,
            selected_chunks=selected,
            retrieved_chunks=retrieved,
            generation=generation,
        )
