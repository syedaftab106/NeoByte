"""Local filtering shared by chat, query rewriting, speech and evaluation."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from typing import Sequence


# Some archived tables concatenate the next column directly onto a USN.
# Copying from forms can introduce extra spaces, slashes or non-breaking hyphens.
_ID_SEPARATOR = r"[\s/\-\u2010-\u2014]{0,4}"
STUDENT_ID = re.compile(_ID_SEPARATOR.join((r"[1-9][A-Z]{2}", r"\d{2}", r"[A-Z]{2,3}", r"\d{3}")), re.I)
EMAIL = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I)
PHONE = re.compile(
    r"(?<!\d)(?:\+?91[ -]?)?(?:[6-9]\d{4}[ -]?\d{5}|0\d{2,4}[ -]?\d{6,8})(?!\d)"
)


def redact_private_text(text: str, *, allow_contacts: bool = False) -> str:
    text = STUDENT_ID.sub("[student identifier omitted]", text)
    if not allow_contacts:
        text = EMAIL.sub("[contact email omitted]", text)
        text = PHONE.sub("[contact number omitted]", text)
    return text


@lru_cache(maxsize=1)
def student_names() -> re.Pattern[str]:
    """Match the known students in the structured records, without copying a roster into code."""
    directory = Path(__file__).resolve().parents[1] / "scraper"
    names = set()
    for filename in ("curated_project_records.json", "curated_student_parent.json"):
        records = json.loads((directory / filename).read_text(encoding="utf-8"))
        for record in records:
            names.update(record.get("creators", []))
            if record.get("fact_type") in {"project_creator", "placement", "rank_holder"}:
                name = record["person_name"]
                names.add(name)
                # Only literal name variants, never topic aliases such as "placement".
                names.update(alias for alias in record.get("query_aliases", [])
                             if len(alias) >= 4 and alias.casefold() in name.casefold())
    patterns = [r"\s+".join(map(re.escape, name.split())) for name in sorted(names, key=len, reverse=True)]
    return re.compile(r"(?<!\w)(?:" + "|".join(patterns or ["(?!)"]) + r")(?!\w)", re.I)


def mask_student_names(
    messages: Sequence[dict[str, str]],
) -> tuple[list[dict[str, str]], dict[str, str]]:
    """Use request-local labels so references survive rewriting and answer generation."""
    labels: dict[str, str] = {}
    pattern = student_names()

    def replace(match: re.Match[str]) -> str:
        name = match.group()
        return labels.setdefault(name, f"[Student_{len(labels) + 1}]")

    masked = [
        {**message, "content": pattern.sub(replace, redact_private_text(message["content"], allow_contacts=True))}
        for message in messages
    ]
    return masked, {label: name for name, label in labels.items()}
