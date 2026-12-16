"""Focused routing for authoritative current undergraduate programme facts."""

from __future__ import annotations

import re
from typing import Any


PROGRAMME_LIST_TERMS = {
    "programme", "programmes", "program", "programs", "course", "courses",
    "branch", "branches", "stream", "streams", "offer", "offers", "offered",
    "offering", "intake",
}
UNDERGRADUATE_TERMS = {"ug", "undergraduate", "engineering"}
UG_PROGRAMMES_RECORD_ID = "student_parent_2026_ug_programmes"
CUTOFF = re.compile(r"\bcut[ -]?offs?\b", re.I)


def supports_cutoff(query: str, content: str) -> bool:
    """A department rank or an unrelated year elsewhere on the page is insufficient."""
    years = set(re.findall(r"\b20\d{2}\b", query))
    for line in content.splitlines():
        if CUTOFF.search(line) and years.issubset(re.findall(r"\b20\d{2}\b", line)):
            return True
    return False


def is_ug_programmes_query(query: str) -> bool:
    """Recognize questions asking which undergraduate engineering options exist."""
    terms = set(re.findall(r"[a-z0-9]+", query.casefold()))
    if terms & {"seats", "intake"} and terms & {"cse", "ece", "eee", "ise", "ete", "aiml", "rai"}:
        return not terms & {"pg", "postgraduate", "mtech", "masters", "mba", "mca", "phd"}
    asks_for_options = bool(terms & PROGRAMME_LIST_TERMS)
    names_undergraduate_route = bool(terms & UNDERGRADUATE_TERMS) or bool(
        re.search(r"\bb\s*\.?\s*e\.?\b", query, re.IGNORECASE)
    )
    return asks_for_options and names_undergraduate_route


def curated_ug_programme_records(
    query: str,
    metadata: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Return the reviewed current UG programme record for a matching query."""
    if not is_ug_programmes_query(query):
        return []
    return [
        item for item in metadata
        if item.get("id") == UG_PROGRAMMES_RECORD_ID
        and item.get("source_type") == "official_student_parent_current"
        and item.get("fact_type") == "course_intake"
    ]
