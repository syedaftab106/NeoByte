import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from rag.rag_pipeline import is_near_duplicate, select_context
from scraper.semantic_search import authority_score, source_priority_score


def result(score, semantic_score, source, content):
    return {
        "score": score,
        "semantic_score": semantic_score,
        "data": {
            "id": source + content[:5],
            "title": "Test",
            "category": "test",
            "source": source,
            "chunk_number": 1,
            "content": content,
        },
    }


class ContextSelectionTests(unittest.TestCase):
    def test_near_duplicate_detection(self):
        self.assertTrue(is_near_duplicate(
            "JNNCE offers engineering programmes and facilities.",
            "JNNCE offers engineering programmes and facilities to students.",
        ))

    def test_selection_is_small_and_source_diverse(self):
        results = [
            result(1.0, 0.8, "one", "JNNCE principal information and qualifications."),
            result(0.95, 0.7, "one", "JNNCE principal information and qualifications students."),
            result(0.90, 0.7, "two", "Official JNNCE contact information and office details."),
            result(0.20, 0.05, "three", "Unrelated fragment."),
        ]
        selected = select_context(results)
        self.assertEqual(len(selected), 2)
        self.assertEqual({chunk["source"] for chunk in selected}, {"one", "two"})

    def test_curated_department_board_has_higher_authority(self):
        legacy = {
            "source_type": "other_official_page",
            "authority": 4,
            "department": "EEE",
            "content": "The department has sanctioned intake of 120 students.",
        }
        curated = {
            "source_type": "curated_department_board",
            "authority": 1,
            "department": "EEE",
            "data_as_of": "2026-04-01",
            "content": "Intake: 60. Data as on: 01-04-2026.",
        }
        self.assertGreater(source_priority_score(curated), source_priority_score(legacy))
        self.assertGreater(authority_score(curated), authority_score(legacy))

    def test_hod_record_is_preferred_over_association_chunk(self):
        person_record = {
            "department": "EEE",
            "fact_type": "hod",
            "source_type": "curated_department_board",
            "authority": 1,
            "content": "Dr. H.B. Suresh is the Professor & Head of the EEE department.",
        }
        assoc_record = {
            "department": "EEE",
            "fact_type": "association",
            "source_type": "other_official_page",
            "authority": 4,
            "content": "Professor and Head: Chairman.",
        }
        self.assertGreater(source_priority_score(person_record), source_priority_score(assoc_record))


if __name__ == "__main__":
    unittest.main()
