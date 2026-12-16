"""Shared local access to the curated project records."""

import json
from functools import lru_cache
from pathlib import Path


PROJECT_INFO_DATA = Path(__file__).resolve().parents[1] / "scraper" / "curated_project_records.json"


@lru_cache(maxsize=1)
def load_project_records() -> dict[str, dict]:
    """Load project-team facts and user-supplied placement evidence."""
    with PROJECT_INFO_DATA.open("r", encoding="utf-8") as source_file:
        records = json.load(source_file)
    if not isinstance(records, list) or any(
        not isinstance(record, dict) or not record.get("id") or not record.get("content")
        for record in records
    ):
        raise ValueError("Curated NeoByte project records must be a JSON array of source records.")
    by_id = {record["id"]: record for record in records}
    if len(by_id) != len(records):
        raise ValueError("Curated NeoByte project record IDs must be unique.")
    return by_id


@lru_cache(maxsize=1)
def shared_person_names() -> tuple[tuple[str, str, str], ...]:
    """Find non-initial names shared by a creator and a faculty member."""
    records = load_project_records().values()
    creators = [row["person_name"] for row in records if row.get("fact_type") == "project_creator"]
    faculty = [row["person_name"] for row in records if row.get("fact_type") == "faculty_member"]
    return tuple(
        (word, creator, teacher)
        for creator in creators
        for teacher in faculty
        for word in creator.casefold().split()
        if len(word) > 1 and word in teacher.casefold().split()
    )
