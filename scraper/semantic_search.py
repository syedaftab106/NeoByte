"""
JNNCE hybrid semantic + lexical retrieval.

This module keeps the existing public interface:
    load_data()
    search(query, index, metadata, model)

It is designed for the JNNCE RAG pipeline and does NOT hard-code
EEE/CSE/ISE/etc. The requested department, role, person, quantity,
or other topic is detected from the query and matched against the
metadata dynamically.

Retrieval flow:
    Query
      -> dense FAISS retrieval
      -> lexical retrieval
      -> rank fusion
      -> intent/entity-aware reranking
      -> final top-K chunks

FAISS IndexFlatIP + normalized embeddings is treated as cosine
similarity, which matches the existing index design.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from urllib.parse import urlparse

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

INDEX_FILE = PROJECT_ROOT / "scraper" / "jnnce_faiss.index"
METADATA_FILE = PROJECT_ROOT / "scraper" / "jnnce_metadata.json"
KNOWLEDGE_BASE_FILE = PROJECT_ROOT / "scraper" / "jnnce_knowledge_base.json"
CURATED_EEE_FILE = PROJECT_ROOT / "scraper" / "curated_eee_department_board.json"
CURATED_STUDENT_PARENT_FILE = PROJECT_ROOT / "scraper" / "curated_student_parent.json"
CURATED_PROJECT_RECORDS_FILE = PROJECT_ROOT / "scraper" / "curated_project_records.json"

MODEL_NAME = "all-MiniLM-L6-v2"


# ============================================================
# RETRIEVAL SETTINGS
# ============================================================

# The corpus is small (~489 chunks), so exhaustive FAISS search
# is cheap and gives us a large candidate pool for reranking.
DENSE_CANDIDATES = 50
LEXICAL_CANDIDATES = 50

# Number returned to the rest of the RAG pipeline.
TOP_K = 10

# Number shown by the terminal interface.
DISPLAY_K = 5

# Reciprocal Rank Fusion constant.
RRF_K = 60.0

# Final score weights.
RRF_WEIGHT = 0.55
DENSE_WEIGHT = 0.25
LEXICAL_WEIGHT = 0.20


# ============================================================
# STOP WORDS
# ============================================================

STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "been", "being",
    "but", "by", "can", "could", "do", "does", "for", "from",
    "had", "has", "have", "how", "i", "in", "into", "is", "it",
    "me", "my", "of", "on", "or", "please", "tell", "that",
    "the", "their", "them", "there", "this", "to", "was", "what",
    "when", "where", "which", "who", "why", "with", "would",
    "you", "your",
}


# These are NOT treated as department identifiers.
INSTITUTION_CODES = {
    "JNNCE",
    "VTU",
    "AICTE",
    "NBA",
    "NAAC",
}


# ============================================================
# INTENT VOCABULARY
# ============================================================

PERSON_TERMS = {
    "hod", "head", "principal", "president", "director",
    "officer", "chairman", "chairperson", "coordinator",
    "incharge", "in-charge", "dean", "registrar", "warden",
    "secretary",
}

CONTACT_TERMS = {
    "email", "mail", "phone", "mobile", "contact", "number",
    "address", "website",
}

QUANTITY_TERMS = {
    "intake", "seat", "seats", "capacity", "strength",
    "population", "enrollment", "enrolment", "count", "number",
    "total", "students", "student", "faculty", "staff",
}

COUNT_TERMS = {
    "how", "many", "number", "count", "total", "overall",
    "strength", "population",
}

OVERVIEW_TERMS = {
    "available", "list", "overview", "departments", "department",
    "programmes", "programs", "program", "courses", "branches",
}

ADMISSION_TERMS = {
    "admission", "admissions", "eligibility", "apply", "application",
    "quota", "fees", "fee", "cutoff", "cut", "documents",
}

FACULTY_TERMS = {
    "faculty", "faculties", "staff", "teacher", "teachers",
    "professor", "professors", "lecturer", "lecturers",
    "teach", "teaches", "teaching",
}

FACILITY_TERMS = {
    "facility", "facilities", "lab", "laboratory", "library",
    "hostel", "canteen", "infrastructure", "transport",
}

EVENT_TERMS = {
    "event", "events", "fest", "festival", "workshop",
    "seminar", "conference", "programme", "program",
}

PLACEMENT_TERMS = {
    "placement", "placements", "recruiter", "recruiters",
    "package", "salary", "companies", "company",
}

RANK_TERMS = {"rank", "ranks", "ranker", "rankers", "holder", "holders", "topper", "toppers"}

# Generic words should not cause a source filename to dominate.
GENERIC_TERMS = {
    "department", "dept", "programme", "program", "course",
    "college", "jnnce", "information", "details", "available",
}


# ============================================================
# TEXT NORMALISATION
# ============================================================

def normalise_text(text: str) -> str:
    """Lowercase and normalise whitespace."""
    text = str(text or "").lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def tokens(text: str) -> list[str]:
    """
    Tokenise text while retaining useful identifiers.

    Examples:
        "What is the intake for EEE?"
        -> ["intake", "eee"]

        "Dr. H. B. Suresh"
        -> ["dr", "h", "b", "suresh"]
    """
    result: list[str] = []

    for word in re.findall(r"[a-z0-9]+", normalise_text(text)):
        if word in STOP_WORDS:
            continue

        # Keep short department-style identifiers such as EEE/ECE/ISE.
        if len(word) < 2:
            continue

        # Very light normalisation. Keep irregular verb inflections useful
        # for natural retrieval ("who teaches in EEE" -> "teach").
        if word == "teaches":
            word = "teach"
        elif word.endswith("ies") and len(word) > 5:
            word = word[:-3] + "y"
        elif word.endswith("s") and len(word) > 4:
            word = word[:-1]

        result.append(word)

    return result


def token_set(text: str) -> set[str]:
    return set(tokens(text))


def normalised_terms(text: str) -> set[str]:
    return token_set(text)


# ============================================================
# METADATA / SOURCE HELPERS
# ============================================================

def source_path(item: dict) -> str:
    return urlparse(str(item.get("source", ""))).path.lower()


def source_filename(item: dict) -> str:
    path = source_path(item)
    return path.rsplit("/", 1)[-1]


def item_text(item: dict) -> str:
    return " ".join(
        [
            str(item.get("title", "")),
            str(item.get("category", "")),
            str(item.get("content", "")),
        ]
    )


def source_stem_tokens(item: dict) -> set[str]:
    filename = source_filename(item)
    stem = re.sub(r"\.[a-z0-9]+$", "", filename)

    # Split camel-ish and separator forms.
    stem = re.sub(r"([a-z])([A-Z])", r"\1 \2", stem)
    stem = re.sub(r"[_\-]+", " ", stem)

    return token_set(stem)


def is_department_source(item: dict) -> bool:
    """
    Detect department pages from metadata/source naming.

    Supports forms such as:
        depteee.html
        deptcse.html
        department-ece.html
        department_ise.html
    """
    filename = source_filename(item)

    if re.search(r"^dept[a-z0-9&]+$", filename.rsplit(".", 1)[0]):
        return True

    if re.search(r"^department[-_][a-z0-9&]+", filename):
        return True

    category = normalise_text(item.get("category", ""))
    title = normalise_text(item.get("title", ""))

    return (
        "department" in category
        or "department" in title
    )


def department_code_from_source(item: dict) -> str | None:
    """
    Extract a department identifier from a department source.

    This is dynamic. No EEE/CSE/ISE list is hard-coded.
    """
    filename = source_filename(item)
    stem = re.sub(r"\.[a-z0-9]+$", "", filename)

    match = re.match(
        r"^dept[-_]?([a-z0-9&]+)$",
        stem,
        flags=re.IGNORECASE,
    )

    if match:
        code = match.group(1).upper()
        if code not in INSTITUTION_CODES:
            return code

    match = re.match(
        r"^department[-_]([a-z0-9&]+)",
        stem,
        flags=re.IGNORECASE,
    )

    if match:
        code = match.group(1).upper()
        if code not in INSTITUTION_CODES:
            return code

    return None


def build_department_catalog(metadata: list[dict]) -> dict[str, set[int]]:
    """
    Build:
        department code -> metadata indices

    from the actual corpus.
    """
    catalog: dict[str, set[int]] = defaultdict(set)

    for index, item in enumerate(metadata):
        code = department_code_from_source(item) or str(item.get("department", "")).upper().strip()
        if code:
            catalog[code].add(index)

    return dict(catalog)


# ============================================================
# QUERY ENTITY DETECTION
# ============================================================

def query_terms(query: str) -> set[str]:
    return token_set(query)


def detect_requested_departments(
    query: str,
    metadata: list[dict],
) -> set[str]:
    """
    Detect department codes by comparing query tokens against the
    department codes actually present in the corpus.

    This prevents random words such as "hod" from being treated
    as department names.
    """
    catalog = build_department_catalog(metadata)
    if not catalog:
        return set()

    words = {
        word.upper()
        for word in re.findall(
            r"\b[A-Za-z0-9&]{2,10}\b",
            query,
        )
        # "Tell me" should not add the mechanical engineering department.
        if word.isupper() or word.lower() not in STOP_WORDS
    }

    requested = {
        code
        for code in catalog
        if code in words
    }

    # Curated records may supply natural-language department aliases in
    # metadata, so queries such as "electrical faculty" work without a
    # department-code keyword list in this module.
    query_normalised = normalise_text(query).replace("&", "and")
    for code, indices in catalog.items():
        for index in indices:
            item = metadata[index]
            aliases = [item.get("department_name", ""), *item.get("department_aliases", [])]
            for alias in aliases:
                alias_normalised = normalise_text(alias).replace("&", "and")
                if alias_normalised and re.search(
                    rf"(?<![a-z0-9]){re.escape(alias_normalised)}(?![a-z0-9])",
                    query_normalised,
                ):
                    requested.add(code)
                    break
            if code in requested:
                break

    return requested


def requested_person_record_indices(
    query: str, metadata: list[dict], *, requested: set[str] | None = None,
) -> list[int]:
    """Return structured EEE people records when a department roster is requested.

    The records remain one-per-person in the curated source. Expanding them
    here lets list questions include the complete roster without duplicating
    people in a separate stored summary record.
    """
    if requested is None:
        requested = detect_requested_departments(query, metadata)
    if not requested:
        return []

    q = normalise_text(query)
    query_compact = normalize_name_text(q)
    # A question about a named person should retrieve that person's record,
    # not expand into a full staff list just because it mentions "professor".
    for item in metadata:
        name = normalize_name_text(item.get("person_name", ""))
        if name and name in query_compact:
            return []

    words = token_set(q)
    technical_terms = {"technical", "technician", "foreman", "instructor", "mechanic"}
    supporting_terms = {"supporting", "attender", "cms"}
    faculty_terms = FACULTY_TERMS

    if words & technical_terms:
        groups = {"technical_staff"}
    elif words & supporting_terms or "support staff" in q:
        groups = {"supporting_staff"}
    elif "staff" in words and not words & (faculty_terms - {"staff"}):
        groups = {"technical_staff", "supporting_staff"}
    elif words & faculty_terms:
        groups = {"faculty"}
    else:
        return []

    # Count questions should be answered from the board's strength record,
    # while list/role questions need the individual person entries.
    count_terms = {"strength", "count", "number", "how", "many", "total"}
    if words & count_terms and not words & {"all", "list", "names", "who", "give"}:
        return []

    designation_filter = None
    if "assistant" in words or "asst" in words:
        designation_filter = "asst professor" if "professor" in words else "asst instructor"
    elif "associate" in words or "assoc" in words:
        designation_filter = "assoc professor"
    elif "foreman" in words:
        designation_filter = "foreman"
    elif "mechanic" in words:
        designation_filter = "mechanic"
    elif "instructor" in words:
        designation_filter = "instructor"

    selected = []
    for index, item in enumerate(metadata):
        if item.get("source_type") != "curated_department_board":
            continue
        item_department = str(item.get("department", "")).upper().strip()
        if item_department not in requested or item.get("staff_group") not in groups:
            continue
        if designation_filter and designation_filter not in normalise_text(item.get("designation", "")):
            continue
        selected.append(index)
    return selected


def detect_intent(query: str) -> dict[str, bool]:
    words = token_set(query)

    return {
        "person": bool(words & PERSON_TERMS),
        "contact": bool(words & CONTACT_TERMS),
        "quantity": bool(words & QUANTITY_TERMS),
        "count": bool(words & COUNT_TERMS),
        "overview": bool(words & OVERVIEW_TERMS),
        "admission": bool(words & ADMISSION_TERMS),
        "faculty": bool(words & FACULTY_TERMS),
        "facility": bool(words & FACILITY_TERMS),
        "event": bool(words & EVENT_TERMS),
        "placement": bool(words & PLACEMENT_TERMS),
        "rank": bool(words & RANK_TERMS),
    }


# ============================================================
# QUERY TYPE HELPERS
# ============================================================

def has_department_scope(
    query: str,
    metadata: list[dict] | None = None,
) -> bool:
    words = query_terms(query)

    if words & {
        "department", "dept", "branch", "course",
        "programme", "program",
    }:
        return True

    if metadata is not None:
        return bool(
            detect_requested_departments(
                query,
                metadata,
            )
        )

    # Fallback for callers that only provide the query.
    possible = {
        word.upper()
        for word in re.findall(
            r"\b[A-Za-z]{2,6}\b",
            query,
        )
    }

    return bool(
        possible - INSTITUTION_CODES
    )


def is_broad_overview_query(
    query: str,
) -> bool:
    words = query_terms(query)
    return bool(
        words & OVERVIEW_TERMS
    )


def is_institution_population_query(
    query: str,
    metadata: list[dict] | None = None,
) -> bool:
    words = query_terms(query)

    return (
        bool(words & {
            "student", "students", "staff", "faculty",
            "population", "strength", "enrollment", "enrolment",
        })
        and bool(words & COUNT_TERMS)
        and not has_department_scope(
            query,
            metadata,
        )
    )


def is_quantity_query(query: str) -> bool:
    words = query_terms(query)

    return bool(
        words & QUANTITY_TERMS
    ) and (
        bool(words & COUNT_TERMS)
        or bool(words & {
            "intake",
            "seat",
            "capacity",
            "strength",
            "population",
            "enrollment",
            "enrolment",
        })
    )


# ============================================================
# LEXICAL RETRIEVAL
# ============================================================

def build_lexical_statistics(
    metadata: list[dict],
):
    """
    Build lightweight BM25-style statistics.

    The corpus is small, so calculating this at query time is still
    inexpensive and avoids another persistent index.
    """
    document_terms: list[Counter[str]] = []
    document_frequency: Counter[str] = Counter()
    document_lengths: list[int] = []

    for item in metadata:
        terms = tokens(item_text(item))
        counts = Counter(terms)

        document_terms.append(counts)
        document_lengths.append(
            max(1, len(terms))
        )

        for term in counts:
            document_frequency[term] += 1

    average_length = (
        sum(document_lengths)
        / max(1, len(document_lengths))
    )

    return (
        document_terms,
        document_frequency,
        document_lengths,
        average_length,
    )


def bm25_scores(
    query: str,
    metadata: list[dict],
) -> list[float]:
    """
    Lightweight BM25 implementation.

    Exact identifiers and rare terms receive more weight than
    common words.
    """
    (
        document_terms,
        document_frequency,
        document_lengths,
        average_length,
    ) = build_lexical_statistics(metadata)

    q_terms = tokens(query)

    if not q_terms:
        return [0.0] * len(metadata)

    unique_query_terms = list(dict.fromkeys(q_terms))

    n = len(metadata)
    k1 = 1.5
    b = 0.75

    raw_scores: list[float] = []

    for doc_terms, doc_length in zip(
        document_terms,
        document_lengths,
    ):
        score = 0.0

        for term in unique_query_terms:
            tf = doc_terms.get(term, 0)

            if tf == 0:
                continue

            df = document_frequency.get(term, 0)

            idf = math.log(
                1.0
                + (
                    (n - df + 0.5)
                    / (df + 0.5)
                )
            )

            denominator = (
                tf
                + k1
                * (
                    1.0
                    - b
                    + b
                    * (
                        doc_length
                        / max(1.0, average_length)
                    )
                )
            )

            score += (
                idf
                * (
                    tf
                    * (k1 + 1.0)
                    / denominator
                )
            )

        raw_scores.append(score)

    maximum = max(raw_scores, default=0.0)

    if maximum <= 0:
        return [0.0] * len(metadata)

    return [
        score / maximum
        for score in raw_scores
    ]


# ============================================================
# FIELD / EXACT MATCH SIGNALS
# ============================================================

def exact_query_term_coverage(
    query: str,
    item: dict,
) -> float:
    """
    Measure how much of the meaningful query vocabulary occurs
    in the chunk.

    This is deliberately a small signal; BM25 already handles
    lexical relevance.
    """
    q = query_terms(query) - GENERIC_TERMS

    if not q:
        return 0.0

    content = token_set(item.get("content", ""))
    title = token_set(item.get("title", ""))
    category = token_set(item.get("category", ""))

    matched = 0.0

    for term in q:
        if term in title:
            matched += 1.5
        elif term in category:
            matched += 1.2
        elif term in content:
            matched += 1.0

    return min(
        1.0,
        matched / len(q),
    )


def phrase_match_score(
    query: str,
    item: dict,
) -> float:
    """
    Give a modest bonus when a meaningful multi-word phrase is
    literally present in the chunk.
    """
    q = normalise_text(query)
    content = normalise_text(item.get("content", ""))
    title = normalise_text(item.get("title", ""))

    if len(q.split()) < 2:
        return 0.0

    if q in content:
        return 1.0

    if q in title:
        return 1.0

    # Try the meaningful words in order.
    words = [
        word
        for word in re.findall(r"[a-z0-9]+", q)
        if word not in STOP_WORDS
    ]

    if len(words) >= 2:
        compact = " ".join(words)

        if compact in content:
            return 0.85

    return 0.0


def query_alias_match_score(query: str, item: dict) -> float:
    """Match user-facing synonyms attached to a structured source record."""
    query_text = normalise_text(query).replace("&", "and")
    query_words = token_set(query_text)
    best = 0.0
    for alias in item.get("query_aliases", []):
        alias_text = normalise_text(alias).replace("&", "and")
        if not alias_text:
            continue
        if re.search(rf"(?<![a-z0-9]){re.escape(alias_text)}(?![a-z0-9])", query_text):
            return 1.0
        alias_words = token_set(alias_text)
        if len(alias_words) > 1 and alias_words.issubset(query_words):
            best = max(best, 0.75)
    return best


# ============================================================
# SOURCE AUTHORITY / STRUCTURED FACTS
# ============================================================

SOURCE_PRIORITY = {
    "official_student_parent_current": 1.0,
    "curated_department_board": 1.0,
    "official_department_page": 0.8,
    "official_institution_page": 0.6,
    "other_official_page": 0.45,
    "other_scraped_page": 0.25,
    "user_supplied_project_record": 0.7,
    "unknown": 0.15,
}


def infer_source_type(item: dict) -> str:
    """Infer the source type without hard-coding any department-specific rules."""
    source_type = str(item.get("source_type", "")).strip().lower()
    if source_type:
        return source_type

    source = str(item.get("source", "")).lower()
    title = str(item.get("title", "")).lower()
    category = str(item.get("category", "")).lower()

    if "department" in source or "dept" in source:
        return "official_department_page"
    if "aboutjnnce" in source or "departments" in source or "ug" in source or "pg" in source:
        return "official_institution_page"
    if any(marker in title for marker in ("faculty", "hod", "head", "intake", "placements")):
        return "official_department_page"
    if "contact" in category or "contact" in source:
        return "other_official_page"
    return "unknown"


def authority_score(item: dict) -> float:
    """Return a generic authority signal for source-aware ranking."""
    priority = SOURCE_PRIORITY.get(infer_source_type(item), 0.15)
    authority = item.get("authority")
    if authority is not None:
        try:
            authority_value = float(authority)
        except (TypeError, ValueError):
            authority_value = 0.0
        if authority_value > 0:
            return max(0.0, priority * (1.2 - (authority_value * 0.15)))
    return priority


def source_priority_score(item: dict) -> float:
    """Compatibility helper used by tests and retrieval ranking."""
    return authority_score(item)


def infer_fact_type(item: dict) -> str:
    fact_type = str(item.get("fact_type", "")).strip().lower()
    if fact_type:
        return fact_type

    content = normalise_text(item.get("content", ""))
    title = normalise_text(item.get("title", ""))

    if re.search(r"\b(\bhod\b|head of the department|professor\s*&\s*head|professor and head)\b", content or title):
        return "hod"
    if re.search(r"\bfaculty\b|\bprofessor\b|\bteacher\b|\bassistant professor\b|\bassociate professor\b", content or title):
        return "faculty"
    if re.search(r"\b(intake|seats?|capacity|sanctioned intake)\b", content or title):
        return "intake"
    if re.search(r"\b(student strength|boys|girls|total students|total student)\b", content or title):
        return "student_strength"
    if re.search(r"\b(placement|placements|lab|laboratory|software|library|grant|mou|services)\b", content or title):
        return "facility"
    return "general"


def fact_type_match_score(query: str, item: dict) -> float:
    """Prefer a fact type that matches the query's intent."""
    fact_type = infer_fact_type(item)
    q = normalise_text(query)
    asks_for_count = bool(re.search(r"\b(how many|number of|count|total|strength)\b", q))

    if re.search(r"\b(eligibility|eligible|qualify|qualification|qualifications)\b", q):
        if fact_type == "eligibility":
            return 1.0
        if fact_type == "postgraduate_admissions" and re.search(r"\b(mba|mca|pg|postgraduate)\b", q):
            return 0.25
        return 0.0

    if re.search(r"\b(document|documents|checklist|paperwork)\b", q):
        return 1.0 if fact_type == "documents" else 0.0

    if re.search(r"\b(workshop|workshops|fdp|seminar|seminars|conference|conferences)\b", q):
        return 1.0 if fact_type in {"workshops", "event", "events"} else 0.0

    if re.search(r"\b(establish|established|establishment|founded|started)\b", q):
        return 1.0 if fact_type == "department_profile" else 0.0

    if re.search(r"\b(technical staff|technician|foreman|instructor|mechanic|supporting staff|support staff)\b", q):
        if fact_type == "technical_staff_strength":
            return 1.0 if asks_for_count else 0.0
        if fact_type.startswith("technical_staff"):
            return 0.25 if asks_for_count else 1.0
        if fact_type.startswith("supporting_staff"):
            return 0.2 if asks_for_count else (1.0 if re.search(r"\b(supporting staff|support staff)\b", q) else 0.0)
        return 0.0

    if re.search(r"\b(intake|seats?|capacity|admission|admit|admitting)\b", q):
        if fact_type == "intake":
            return 1.0
        if fact_type == "student_strength" and not re.search(r"\b(admit|admitting|admission|intake|seats?|capacity)\b", q):
            return 0.5
        return 0.0

    if re.search(r"\b(hod|head of|head of the department|heads)\b", q):
        if fact_type == "hod":
            return 1.0
        if fact_type in {"faculty", "faculty_person", "association"}:
            return -0.35
        return 0.0

    if re.search(r"\b(faculty|faculties|teacher|teachers|professor|professors)\b", q):
        if asks_for_count:
            if fact_type == "faculty_strength":
                return 1.0
            if fact_type in {"faculty", "faculty_person"}:
                return 0.25
        if fact_type in {"faculty", "faculty_person"}:
            return 1.0
        if fact_type == "hod":
            return 0.25
        return 0.0

    if re.search(r"\b(teaches|teach|teaching)\b", q):
        return 1.0 if fact_type in {"faculty", "faculty_person", "hod"} else 0.0

    if re.search(r"\b(student strength|students in|how many students)\b", q):
        if fact_type == "student_strength":
            return 1.0
        return 0.0

    if re.search(r"\b(rank|ranker|rankers|rank holder|rank holders|topper|toppers)\b", q):
        if fact_type == "rank_holder":
            return 1.0
        if fact_type in {"academic_accomplishment", "award"}:
            return 0.25
        return 0.0

    return 0.0


def normalize_name_text(value: str | None) -> str:
    value = re.sub(r"[^a-z0-9]+", "", str(value or "").lower())
    return value.strip()


def person_name_score(query: str, item: dict) -> float:
    """Reward records whose person name matches the query, while avoiding unrelated award mentions."""
    query_name_tokens = [
        normalize_name_text(part)
        for part in re.split(r"\b(?:who is|tell me about|about|dr|professor|mr|ms|mrs)\b", query.lower())
        if part.strip()
    ]
    query_names = [token for token in query_name_tokens if len(token) >= 3]
    if not query_names:
        return 0.0

    candidate_text = " ".join([
        str(item.get("person_name", "")),
        str(item.get("title", "")),
        str(item.get("content", "")),
    ])
    candidate_norm = normalize_name_text(candidate_text)

    for name in query_names:
        if name in candidate_norm:
            return 1.0
    return 0.0


def department_match_score(
    query: str,
    item: dict,
    metadata: list[dict],
    *,
    requested: set[str] | None = None,
) -> float:
    """
    Score department-specific relevance.

    Crucially, this is a source/entity signal, not an arbitrary
    EEE-specific boost.
    """
    if requested is None:
        requested = detect_requested_departments(query, metadata)

    if not requested:
        return 0.0

    item_code = department_code_from_source(item)
    item_department = str(item.get("department", "")).upper().strip()

    if item_code is not None:
        if item_code in requested:
            return 1.0
        return -0.60

    if item_department and item_department in requested:
        return 1.0

    text = normalise_text(item_text(item))
    for code in requested:
        if re.search(rf"\b{re.escape(code.lower())}\b", text):
            return 0.12

    return 0.0


# ============================================================
# ROLE / PERSON RELEVANCE
# ============================================================

def role_evidence_score(
    query: str,
    item: dict,
) -> float:
    """
    Score evidence for person/role questions without assuming
    any particular department or person name.
    """
    intent = detect_intent(query)

    if not intent["person"]:
        return 0.0

    content = normalise_text(item.get("content", ""))
    title = normalise_text(item.get("title", ""))
    source = source_path(item)

    score = 0.0

    # Requested role terms.
    requested_roles = {
        word
        for word in token_set(query)
        if word in PERSON_TERMS
    }

    # A page dedicated to the requested office is stronger role evidence than
    # incidental mentions such as "principal sum" or an event introduction.
    filename = source_filename(item).rsplit(".", 1)[0]
    if any(role in token_set(filename) for role in requested_roles):
        score += 0.40

    role_hits = sum(
        1
        for role in requested_roles
        if re.search(
            rf"\b{re.escape(role)}\b",
            content,
        )
    )

    if role_hits:
        score += min(
            0.30,
            0.18 * role_hits,
        )

    # Strong HOD/head evidence.
    if requested_roles & {"hod", "head"}:
        if re.search(
            r"\bprofessor\s+(?:and|&)\s+head\b",
            content,
        ):
            score += 0.35

        if re.search(
            r"\bhead\s+of\s+(?:the\s+)?department\b",
            content,
        ):
            score += 0.30

        if re.search(
            r"\bhod\b",
            content,
        ):
            score += 0.30

    # Teaching-faculty sections are strong evidence for named
    # departmental heads.
    if (
        "teaching faculty" in content
        and re.search(
            r"\bprofessor\s+(?:and|&)\s+head\b|\bhod\b",
            content,
        )
    ):
        score += 0.30

    # A person-looking name plus role wording is useful.
    has_name = bool(
        re.search(
            r"\b(?:dr|doctor|professor|prof|mr|mrs|ms)\.?\s+"
            r"[a-z][a-z]+",
            content,
        )
    )

    if has_name and role_hits:
        score += 0.12

    # Association/committee titles can contain "chairman" or
    # "head" without actually identifying the requested office.
    if re.search(
        r"\b(?:office bearers|association|committee|"
        r"chairman|chairperson)\b",
        content,
    ):
        score -= 0.20

    # Contact pages should not dominate "who is X?" questions.
    if "contact" in source:
        score -= 0.25

    # If the question specifically asks for contact details,
    # reverse that penalty.
    if intent["contact"]:
        if any(
            marker in content
            for marker in (
                "@",
                "phone",
                "mobile",
                "contact",
            )
        ):
            score += 0.20

    # Exact requested role in the title is useful.
    title_role_hits = sum(
        1
        for role in requested_roles
        if role in title
    )

    score += min(
        0.15,
        0.08 * title_role_hits,
    )

    return max(-0.50, min(1.0, score))


def contact_relevance_score(
    query: str,
    item: dict,
    metadata: list[dict],
    *,
    requested: set[str] | None = None,
) -> float:
    """Prefer contact records that mention the queried department, generically."""
    if not detect_intent(query)["contact"]:
        return 0.0

    source = source_path(item)
    content = normalise_text(item_text(item))
    has_contact_detail = "@" in content or bool(
        re.search(r"\b(phone|mobile|extension|extn)\b", content)
    )
    if not has_contact_detail:
        return 0.0

    if requested is None:
        requested = detect_requested_departments(query, metadata)
    if requested:
        terms = token_set(content)
        has_requested_department = any(code.lower() in terms for code in requested)
        if not has_requested_department:
            return 0.0
        return 1.0 if "contact" in source else 0.85
    return 0.45 if "contact" in source else 0.0


def dedicated_role_page_score(query: str, item: dict) -> float:
    """Score a source whose filename directly names a requested office."""
    requested_roles = token_set(query) & PERSON_TERMS
    if not requested_roles:
        return 0.0
    return 1.0 if requested_roles & token_set(source_filename(item)) else 0.0


# ============================================================
# QUANTITY / NUMBER RELEVANCE
# ============================================================

def quantity_evidence_score(
    query: str,
    item: dict,
) -> float:
    if not is_quantity_query(query):
        return 0.0

    content = normalise_text(
        item.get("content", "")
    )

    q_words = query_terms(query)

    score = 0.0

    requested_quantity_terms = (
        q_words
        & QUANTITY_TERMS
    )

    for term in requested_quantity_terms:
        if re.search(
            rf"\b{re.escape(term)}\b",
            content,
        ):
            score += 0.08

    if re.search(
        r"\b\d[\d,]*\b",
        content,
    ):
        score += 0.12

    if re.search(
        r"\b(?:intake|seats?|capacity|"
        r"strength|population|total\s+number|"
        r"number\s+of)\b",
        content,
    ):
        score += 0.15

    # Particularly useful for "intake" questions.
    if "intake" in q_words:
        if re.search(
            r"\bsanctioned\s+intake\b",
            content,
        ):
            score += 0.25
        elif re.search(
            r"\bintake\b",
            content,
        ):
            score += 0.15

    if re.search(
        r"\b(?:intake|seats?|capacity|strength)\b"
        r".{0,160}\b\d[\d,]*\b",
        content,
    ):
        score += 0.20

    return min(
        0.75,
        score,
    )


# ============================================================
# INSTITUTION-LEVEL POPULATION RELEVANCE
# ============================================================

def institution_population_score(
    query: str,
    item: dict,
) -> float:
    if not is_institution_population_query(
        query
    ):
        return 0.0

    content = normalise_text(
        item.get("content", "")
    )

    category = normalise_text(
        item.get("category", "")
    )

    score = 0.0

    if category == "general_information":
        score += 0.35

    if re.search(
        r"\b\d[\d,]*\b",
        content,
    ):
        score += 0.20

    if re.search(
        r"\b(?:total|overall|strength|population|"
        r"students|student|staff|faculty)\b",
        content,
    ):
        score += 0.25

    # Prefer explicit institution-level wording.
    if re.search(
        r"\b(?:college|institution|jnnce)\b",
        content,
    ):
        score += 0.10

    return min(
        0.75,
        score,
    )


# ============================================================
# SOURCE / CONTENT TYPE RELEVANCE
# ============================================================

def source_type_score(
    query: str,
    item: dict,
) -> float:
    """
    Small intent-aware preference for likely authoritative page
    types. This never overrides a strong semantic/lexical match.
    """
    intent = detect_intent(query)

    category = normalise_text(
        item.get("category", "")
    )

    source = source_path(item)
    content = normalise_text(
        item.get("content", "")
    )

    score = 0.0
    source_type = infer_source_type(item)
    score += 0.30 * authority_score(item)

    if intent["faculty"]:
        if "faculty" in category or "faculty" in content:
            score += 0.18

    if intent["facility"]:
        if "facility" in category or "facility" in content:
            score += 0.12

    if intent["admission"]:
        if (
            "admission" in category
            or "admission" in source
            or "admission" in content
        ):
            score += 0.18

    if intent["placement"]:
        if (
            "placement" in category
            or "placement" in source
            or "placement" in content
        ):
            score += 0.18

    if intent["event"]:
        if (
            "event" in category
            or "event" in source
        ):
            score += 0.12

    if intent["contact"]:
        if "contact" in source or "contact" in category:
            score += 0.12

    if intent["rank"]:
        if "rank" in category or infer_fact_type(item) == "rank_holder":
            score += 0.35
        if source_type == "official_student_parent_current":
            score += 0.12

    if source_type in {"curated_department_board", "official_department_page"}:
        score += 0.15

    return min(score, 1.5)


# ============================================================
# RANK FUSION
# ============================================================

def reciprocal_rank_fusion(
    dense_scores: dict[int, float],
    lexical_scores_: dict[int, float],
) -> dict[int, float]:
    """
    Fuse dense and lexical rankings using Reciprocal Rank Fusion.

    This avoids directly adding scores that live on different
    distributions.
    """
    fused = defaultdict(float)

    dense_ranked = sorted(
        dense_scores,
        key=dense_scores.get,
        reverse=True,
    )

    lexical_ranked = sorted(
        lexical_scores_,
        key=lexical_scores_.get,
        reverse=True,
    )

    for rank, index_position in enumerate(
        dense_ranked,
        start=1,
    ):
        fused[index_position] += (
            1.0 / (RRF_K + rank)
        )

    for rank, index_position in enumerate(
        lexical_ranked,
        start=1,
    ):
        fused[index_position] += (
            1.0 / (RRF_K + rank)
        )

    return dict(fused)


# ============================================================
# SEARCH
# ============================================================

def search(
    query: str,
    index,
    metadata: list[dict],
    model,
):
    """
    Retrieve and rerank JNNCE chunks.

    Return format is intentionally compatible with the existing
    RAG pipeline:

        {
            "score": ...,
            "semantic_score": ...,
            "data": metadata_item
        }
    """
    query = str(query).strip()

    if not query:
        return []

    if not metadata:
        return []

    # --------------------------------------------------------
    # Dense retrieval
    # --------------------------------------------------------

    query_embedding = model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    dense_k = min(
        DENSE_CANDIDATES,
        int(index.ntotal),
    )

    dense_scores_array, dense_indices_array = index.search(
        query_embedding,
        dense_k,
    )

    dense_scores: dict[int, float] = {}
    dense_rank: dict[int, int] = {}

    for rank, (
        score,
        index_position,
    ) in enumerate(
        zip(
            dense_scores_array[0],
            dense_indices_array[0],
        ),
        start=1,
    ):
        index_position = int(index_position)

        if index_position < 0:
            continue

        dense_scores[index_position] = float(score)
        dense_rank[index_position] = rank

    # For a department roster question, include every matching structured
    # person record, even when dense top-k would otherwise truncate the list.
    # Department detection scans the entire corpus. Resolve once per search,
    # including an empty set for queries with no department scope.
    requested_departments = detect_requested_departments(query, metadata)
    roster_indices = requested_person_record_indices(query, metadata, requested=requested_departments)
    missing_roster_indices = [
        position for position in roster_indices if position not in dense_scores
    ]
    if missing_roster_indices:
        roster_texts = [
            f"{metadata[position].get('title', '')}\n{metadata[position].get('content', '')}"
            for position in missing_roster_indices
        ]
        roster_vectors = np.asarray(
            model.encode(roster_texts, convert_to_numpy=True, normalize_embeddings=True),
            dtype="float32",
        )
        query_vector = np.asarray(query_embedding, dtype="float32").reshape(-1)
        for position, vector in zip(missing_roster_indices, roster_vectors):
            dense_scores[position] = float(np.dot(vector, query_vector))

    # --------------------------------------------------------
    # Lexical retrieval
    # --------------------------------------------------------

    lexical_all = bm25_scores(
        query,
        metadata,
    )

    lexical_ranked_all = sorted(
        range(len(metadata)),
        key=lambda i: lexical_all[i],
        reverse=True,
    )

    lexical_candidates = [
        i
        for i in lexical_ranked_all[:LEXICAL_CANDIDATES]
        if lexical_all[i] > 0.0
    ]

    lexical_scores_map = {
        i: float(lexical_all[i])
        for i in lexical_candidates
    }

    # --------------------------------------------------------
    # Candidate union
    # --------------------------------------------------------

    candidate_indices = set(
        dense_scores
    ) | set(
        lexical_scores_map
    )

    # --------------------------------------------------------
    # RRF
    # --------------------------------------------------------

    fused_scores = reciprocal_rank_fusion(
        dense_scores,
        lexical_scores_map,
    )

    # --------------------------------------------------------
    # Reranking
    # --------------------------------------------------------

    ranked = []

    for index_position in candidate_indices:
        item = metadata[index_position]

        if (
            requested_departments
            and item.get("source_type") == "curated_department_board"
            and item.get("department")
            and str(item["department"]).upper() not in requested_departments
        ):
            continue

        # The legacy admission landing page and the mixed-age homepage contain
        # facts that conflict with the 2026-27 UG page. Do not use them for
        # mutable admission, eligibility, intake, or fee answers.
        if is_current_admission_query(query) and (
            source_filename(item) == "admission.html"
            or source_path(item).rstrip("/") == "/jnndemo"
        ):
            continue
        if is_current_rank_query(query) and source_path(item).rstrip("/") == "/jnndemo":
            continue

        semantic = dense_scores.get(
            index_position,
            0.0,
        )

        lexical = lexical_all[
            index_position
        ]

        rrf = fused_scores.get(
            index_position,
            0.0,
        )

        # Small exact-match signal.
        coverage = exact_query_term_coverage(
            query,
            item,
        )

        phrase = phrase_match_score(
            query,
            item,
        )

        # Entity / intent signals.
        department_score = (
            department_match_score(
                query,
                item,
                metadata,
                requested=requested_departments,
            )
            if requested_departments
            else 0.0
        )

        role_score = role_evidence_score(
            query,
            item,
        )

        quantity_score = quantity_evidence_score(
            query,
            item,
        )

        population_score = institution_population_score(
            query,
            item,
        )

        type_score = source_type_score(
            query,
            item,
        )

        fact_type_score = fact_type_match_score(query, item)
        alias_score = query_alias_match_score(query, item)
        person_score = person_name_score(query, item)
        contact_score = contact_relevance_score(
            query, item, metadata, requested=requested_departments,
        )
        dedicated_role_score = dedicated_role_page_score(query, item)

        # ----------------------------------------------------
        # Base score
        # ----------------------------------------------------
        #
        # RRF is the main fusion signal.
        # Dense and lexical similarity are additional evidence,
        # not blindly added raw scores.
        # ----------------------------------------------------

        final_score = (
            RRF_WEIGHT * rrf
            + DENSE_WEIGHT * max(
                0.0,
                semantic,
            )
            + LEXICAL_WEIGHT * lexical
        )

        # Exact lexical evidence.
        final_score += (
            0.08 * coverage
            + 0.05 * phrase
        )

        # Intent/entity reranking.
        #
        # These values are deliberately bounded so that one
        # metadata rule cannot completely replace retrieval.
        final_score += (
            0.22 * department_score
        )

        final_score += (
            0.18 * role_score
        )

        final_score += (
            0.12 * quantity_score
        )

        final_score += (
            0.10 * population_score
        )

        final_score += (
            0.18 * type_score
        )

        final_score += (
            0.22 * fact_type_score
        )

        final_score += (
            0.10 * alias_score
        )

        final_score += (
            0.25 * person_score
        )

        final_score += (
            0.50 * contact_score
        )

        final_score += (
            0.55 * dedicated_role_score
        )

        ranked.append(
            {
                "score": float(final_score),
                "semantic_score": float(semantic),
                "lexical_score": float(lexical),
                "rrf_score": float(rrf),
                "data": item,
            }
        )

    # --------------------------------------------------------
    # Sort
    # --------------------------------------------------------

    ranked.sort(
        key=lambda result: (
            result["score"],
            result["semantic_score"],
            result["lexical_score"],
        ),
        reverse=True,
    )

    # --------------------------------------------------------
    # Return only the public fields expected by the RAG layer.
    # --------------------------------------------------------

    if roster_indices:
        roster_ids = {metadata[position].get("id") for position in roster_indices}
        ranked = [result for result in ranked if result["data"].get("id") in roster_ids]

    result_limit = max(TOP_K, len(roster_indices))
    return [
        {
            "score": result["score"],
            "semantic_score": result["semantic_score"],
            "data": result["data"],
        }
        for result in ranked[:result_limit]
    ]


def is_current_admission_query(query: str) -> bool:
    terms = token_set(query)
    return bool(terms & {
        "admission", "admissions", "fee", "fees", "tuition", "eligibility",
        "intake", "seat", "seats", "apply", "application", "document",
        "documents", "quota", "cet", "comedk",
    })


def is_current_rank_query(query: str) -> bool:
    terms = token_set(query)
    return bool(terms & RANK_TERMS) and bool(terms & {"this", "current", "year", "latest", "today"})


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    """Load source artifacts and add curated records to an in-memory FAISS copy."""

    if not INDEX_FILE.exists():
        raise FileNotFoundError(
            f"FAISS index not found: {INDEX_FILE}"
        )

    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    print("Loading FAISS index...")
    index = faiss.read_index(
        str(INDEX_FILE)
    )

    print("Loading metadata...")
    with open(
        METADATA_FILE,
        "r",
        encoding="utf-8",
    ) as file:
        metadata = json.load(file)

    if index.ntotal != len(metadata):
        raise RuntimeError(
            "FAISS/metadata mismatch: "
            f"index={index.ntotal}, metadata={len(metadata)}"
        )

    if not isinstance(metadata, list) or any(not isinstance(item, dict) for item in metadata):
        raise RuntimeError("Metadata must be a JSON list of chunk objects.")

    if KNOWLEDGE_BASE_FILE.exists():
        with open(KNOWLEDGE_BASE_FILE, "r", encoding="utf-8") as file:
            knowledge_base = json.load(file)
        if not isinstance(knowledge_base, list) or len(knowledge_base) != len(metadata):
            raise RuntimeError(
                "Knowledge-base/metadata mismatch: "
                f"knowledge_base={len(knowledge_base) if isinstance(knowledge_base, list) else 'invalid'}, "
                f"metadata={len(metadata)}"
            )
        validate_source_artifacts(metadata, knowledge_base)

    print("Loading embedding model...")
    try:
        model = SentenceTransformer(MODEL_NAME)
    except Exception as error:
        raise RuntimeError(
            f"Could not load embedding model {MODEL_NAME}. Verify network/cache access."
        ) from error

    get_dimension = getattr(model, "get_embedding_dimension", None)
    if get_dimension is None:
        get_dimension = model.get_sentence_embedding_dimension
    embedding_dimension = get_dimension()
    if index.d != embedding_dimension:
        raise RuntimeError(
            "FAISS/embedding dimension mismatch: "
            f"index={index.d}, embedding_model={embedding_dimension}"
        )

    # Keep the archived scraper output and its index untouched. Curated board
    # facts are a separate, higher-authority source layer appended only to the
    # in-memory index used for this process.
    for curated_file in (CURATED_EEE_FILE, CURATED_STUDENT_PARENT_FILE, CURATED_PROJECT_RECORDS_FILE):
        if not curated_file.exists():
            continue
        with open(curated_file, "r", encoding="utf-8") as file:
            curated_records = json.load(file)
        if not isinstance(curated_records, list) or any(
            not isinstance(item, dict) or not item.get("content") for item in curated_records
        ):
            raise RuntimeError(f"Curated records must be a JSON list of source records: {curated_file.name}")
        if curated_records:
            texts = [f"{item.get('title', '')}\n{item['content']}" for item in curated_records]
            vectors = np.asarray(
                model.encode(texts, convert_to_numpy=True, normalize_embeddings=True),
                dtype="float32",
            )
            if vectors.shape != (len(curated_records), embedding_dimension):
                raise RuntimeError("Curated records have an invalid embedding shape.")
            index.add(vectors)
            metadata.extend(curated_records)

    return (
        index,
        metadata,
        model,
    )


def validate_source_artifacts(metadata: list[dict], knowledge_base: list[dict]) -> None:
    """Fail early if chunk IDs/order or citation metadata drifted from the corpus."""
    metadata_ids = [item.get("id") for item in metadata]
    knowledge_ids = [item.get("id") for item in knowledge_base]
    if len(set(metadata_ids)) != len(metadata_ids) or len(set(knowledge_ids)) != len(knowledge_ids):
        raise RuntimeError("Knowledge-base/metadata contain duplicate chunk IDs")
    if metadata_ids != knowledge_ids:
        raise RuntimeError("Knowledge-base/metadata chunk IDs or order do not match")
    fields = ("category", "title", "source", "chunk_number", "content")
    for position, (item, chunk) in enumerate(zip(metadata, knowledge_base)):
        for field in fields:
            if (field in item or field in chunk) and item.get(field) != chunk.get(field):
                raise RuntimeError(
                    f"Knowledge-base/metadata {field} mismatch at chunk {position}"
                )
        source = item.get("source")
        if source is not None and not str(source).startswith(("https://", "http://")):
            raise RuntimeError(f"Metadata has an invalid source URL at chunk {position}")


# ============================================================
# DEBUG SUMMARY
# ============================================================

def query_debug_info(
    query: str,
    metadata: list[dict],
) -> str:
    """Return a compact description of detected query intent."""
    intent = detect_intent(query)
    departments = detect_requested_departments(
        query,
        metadata,
    )

    active_intents = [
        name
        for name, enabled in intent.items()
        if enabled
    ]

    return (
        f"Departments={sorted(departments) or ['none']} | "
        f"Intent={active_intents or ['general']}"
    )


# ============================================================
# TERMINAL INTERFACE
# ============================================================

def main():
    print("=" * 70)
    print("JNNCE HYBRID SEMANTIC SEARCH")
    print("=" * 70)

    index, metadata, model = load_data()

    print(
        f"\nKnowledge chunks: {len(metadata)}"
    )

    # Show the dynamically discovered department codes once.
    department_catalog = build_department_catalog(
        metadata
    )

    if department_catalog:
        print(
            "Detected departments: "
            + ", ".join(
                sorted(department_catalog)
            )
        )

    while True:
        query = input(
            "\nEnter your question (or type 'exit'): "
        ).strip()

        if query.lower() == "exit":
            break

        if not query:
            continue

        print(
            "\n"
            + query_debug_info(
                query,
                metadata,
            )
        )

        results = search(
            query,
            index,
            metadata,
            model,
        )

        print("\n" + "=" * 70)
        print(
            f"TOP {min(DISPLAY_K, len(results))} RESULTS"
        )
        print("=" * 70)

        for number, result in enumerate(
            results[:DISPLAY_K],
            start=1,
        ):
            data = result["data"]

            print(
                f"\n[{number}] "
                f"Score: {result['score']:.4f} "
                f"| Semantic: {result['semantic_score']:.4f}"
            )

            print(
                f"Category: {data.get('category', '')}"
            )

            print(
                f"Source: {data.get('source', '')}"
            )

            print(
                f"Title: {data.get('title', '')}"
            )

            print("-" * 70)


if __name__ == "__main__":
    main()
