"""Measure retrieval and RAG-context coverage on a curated JNNCE question set.

This evaluation does not call Groq and does not score generated-answer quality.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scraper"))

import semantic_search  # noqa: E402
from rag.rag_pipeline import select_context  # noqa: E402


DEFAULT_CASES = PROJECT_ROOT / "evaluation" / "retrieval_cases.json"


def relevant_record_ranks(results: list[dict[str, Any]], relevant_ids: set[str]) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for rank, result in enumerate(results, start=1):
        record_id = str(result.get("data", {}).get("id", ""))
        if record_id in relevant_ids and record_id not in ranks:
            ranks[record_id] = rank
    return ranks


def evaluate_case(
    case: dict[str, Any],
    index: Any,
    metadata: list[dict[str, Any]],
    model: Any,
) -> dict[str, Any]:
    query = str(case["query"])
    relevant_ids = {str(value) for value in case["relevant_ids"]}
    results = semantic_search.search(query, index, metadata, model)
    ranks = relevant_record_ranks(results, relevant_ids)
    rank = max(ranks.values()) if relevant_ids.issubset(ranks) else None
    selected = select_context(results, query, metadata)
    selected_ids = {str(item.get("id", "")) for item in selected}
    context_hit = relevant_ids.issubset(selected_ids)
    reciprocal_rank = sum(1.0 / ranks[item_id] if item_id in ranks else 0.0 for item_id in relevant_ids)
    reciprocal_rank /= len(relevant_ids)
    return {
        "id": case["id"],
        "category": case["category"],
        "query": query,
        "relevant_ids": sorted(relevant_ids),
        "rank": rank,
        "hit_at_1": rank == 1,
        "hit_at_5": rank is not None and rank <= 5,
        "hit_at_10": rank is not None and rank <= 10,
        "context_hit": context_hit,
        "reciprocal_rank": reciprocal_rank,
        "top_results": [
            {
                "id": result.get("data", {}).get("id"),
                "title": result.get("data", {}).get("title"),
                "score": round(float(result.get("score", 0.0)), 4),
            }
            for result in results[:5]
        ],
        "selected_ids": sorted(selected_ids),
    }


def ratio(value: int, total: int) -> str:
    return f"{value}/{total} ({value / total:.1%})" if total else "0/0 (n/a)"


def summarize(results: list[dict[str, Any]]) -> dict[str, Any]:
    total = len(results)
    summary = {
        "case_count": total,
        "hit_at_1": sum(bool(item["hit_at_1"]) for item in results),
        "hit_at_5": sum(bool(item["hit_at_5"]) for item in results),
        "hit_at_10": sum(bool(item["hit_at_10"]) for item in results),
        "selected_context_hit": sum(bool(item["context_hit"]) for item in results),
        "mean_reciprocal_rank": (
            sum(float(item["reciprocal_rank"]) for item in results) / total if total else 0.0
        ),
        "categories": {},
    }
    category_cases: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in results:
        category_cases[str(item["category"])].append(item)
    for category, cases in sorted(category_cases.items()):
        size = len(cases)
        summary["categories"][category] = {
            "case_count": size,
            "hit_at_5": sum(bool(item["hit_at_5"]) for item in cases),
            "selected_context_hit": sum(bool(item["context_hit"]) for item in cases),
        }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES, help="JSON benchmark file")
    parser.add_argument("--output", type=Path, help="Optional path to save detailed results as JSON")
    args = parser.parse_args()

    case_file = args.cases if args.cases.is_absolute() else PROJECT_ROOT / args.cases
    payload = json.loads(case_file.read_text(encoding="utf-8"))
    cases = payload.get("cases")
    if not isinstance(cases, list) or not cases:
        raise SystemExit(f"No evaluation cases found in {case_file}")

    index, metadata, model = semantic_search.load_data()
    known_ids = {str(item.get("id", "")) for item in metadata}
    for case in cases:
        missing = set(case.get("relevant_ids", [])) - known_ids
        if missing:
            raise SystemExit(f"Case {case.get('id')} references missing record IDs: {sorted(missing)}")

    results = [evaluate_case(case, index, metadata, model) for case in cases]
    summary = summarize(results)
    total = summary["case_count"]

    print(f"JNNCE retrieval evaluation: {total} questions")
    print(f"Hit@1:                 {ratio(summary['hit_at_1'], total)}")
    print(f"Hit@5:                 {ratio(summary['hit_at_5'], total)}")
    print(f"Hit@10:                {ratio(summary['hit_at_10'], total)}")
    print(f"Selected-context hit:  {ratio(summary['selected_context_hit'], total)}")
    print(f"Mean reciprocal rank:  {summary['mean_reciprocal_rank']:.3f}")
    print("\nBy category:")
    for category, values in summary["categories"].items():
        size = values["case_count"]
        print(
            f"  {category}: Hit@5 {ratio(values['hit_at_5'], size)}; "
            f"context {ratio(values['selected_context_hit'], size)}"
        )

    failures = [item for item in results if not item["context_hit"]]
    if failures:
        print("\nQuestions whose expected record did not reach selected context:")
        for item in failures:
            top = ", ".join(str(entry["id"]) for entry in item["top_results"])
            print(f"  {item['id']}: {item['query']}\n    expected={item['relevant_ids']}\n    top5={top}")
    else:
        print("\nAll expected records reached the selected RAG context.")

    if args.output:
        output_path = args.output if args.output.is_absolute() else PROJECT_ROOT / args.output
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps({"summary": summary, "results": results}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"\nDetailed results saved to {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
