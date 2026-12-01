"""Regression checks for evidence in the current JNNCE hybrid index."""

import sys

sys.path.insert(0, "scraper")

import semantic_search as search  # noqa: E402


VALIDATION_CASES = [
    ("who is the hod of eee", ("depteee.html",), ("suresh",)),
    ("who is the hod of cse", ("deptcse.html", "depaiml.html"), ("jalesh", "hod")),
    ("who is the hod of ece", ("deptece.html",), ("hod", "head")),
    ("what is the intake for eee", ("depteee.html",), ("intake",)),
    ("how can i contact the hod of eee", ("contact.html",), ("hod_eee@jnnce.ac.in",)),
    ("how can i contact the hod of ise", ("deptise.html", "contact.html"), ("hod_ise@jnnce.ac.in",)),
    ("who is the principal", ("principal.html",), ("dr. y. vijaya kumar",)),
    ("when are the admissions happening", ("admissioncontact.html",), ("2026",)),
    ("who is k b veeresha", ("depteee.html",), ("veeresha",)),
]


def passes(case, results):
    query, expected_sources, expected_content = case
    for result in results:
        item = result["data"]
        content = item["content"].lower()
        source = item["source"].lower()
        if any(name in source for name in expected_sources) and any(
            evidence in content for evidence in expected_content
        ):
            return item
    return None


def main():
    index, metadata, model = search.load_data()
    failures = []
    for case in VALIDATION_CASES:
        query = case[0]
        result = passes(case, search.search(query, index, metadata, model))
        if result:
            print(f"PASS: {query} -> {result['source']}")
        else:
            print(f"FAIL: {query} -> no matching evidence in top retrieval results")
            failures.append(query)
    if failures:
        raise SystemExit(f"Retrieval validation failed: {', '.join(failures)}")


if __name__ == "__main__":
    main()
