import json
import unittest
from pathlib import Path

from rag.admissions_context import curated_ug_programme_records, is_ug_programmes_query, supports_cutoff


ROOT = Path(__file__).resolve().parents[1]


class UndergraduateProgrammeRoutingTests(unittest.TestCase):
    def test_cutoff_year_must_belong_to_the_cutoff_evidence(self):
        content = "Admission cycle 2026\nKCET Cut Off Ranks 2025-26"
        self.assertTrue(supports_cutoff("What was the 2025 cutoff?", content))
        self.assertFalse(supports_cutoff("What was the 2026 cutoff?", content))

    @classmethod
    def setUpClass(cls):
        with (ROOT / "scraper" / "curated_student_parent.json").open(encoding="utf-8") as source:
            cls.metadata = json.load(source)

    def test_routes_natural_be_programme_questions_to_the_current_record(self):
        for query in (
            "Which BE programmes are offered for 2026–27?",
            "What B.E. courses can I apply for?",
            "List the undergraduate engineering branches",
        ):
            with self.subTest(query=query):
                records = curated_ug_programme_records(query, self.metadata)
                self.assertEqual([item["id"] for item in records], ["student_parent_2026_ug_programmes"])

    def test_does_not_route_unrelated_or_postgraduate_questions_to_be_record(self):
        for query in (
            "What are the MBA programmes?",
            "How much is the BE management fee?",
            "Who is the EEE HOD?",
        ):
            with self.subTest(query=query):
                self.assertFalse(is_ug_programmes_query(query))
                self.assertEqual(curated_ug_programme_records(query, self.metadata), [])

    def test_record_contains_all_ten_current_programmes_and_sanctioned_intakes(self):
        record = curated_ug_programme_records(
            "Which BE programmes are offered for 2026–27?", self.metadata
        )[0]
        expected = (
            "Civil Engineering 60; Mechanical Engineering 60; Electrical and Electronics Engineering (EEE) 60; "
            "Electronics and Communication Engineering (ECE) 120; Computer Science and Engineering (CSE) 240; "
            "Computer Science and Engineering (Data Science) 60; Information Science and Engineering (ISE) 180; "
            "Electronics and Telecommunication Engineering (ETE) 60; Artificial Intelligence and Machine Learning (AIML) 120; "
            "Robotics and Artificial Intelligence (RAI) 60."
        )
        self.assertIn(expected, record["content"])


if __name__ == "__main__":
    unittest.main()
