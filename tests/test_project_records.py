"""Regression coverage for NeoByte creator and placement information."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scraper"))

from api.main import SourceReference, _campus_journey_payload  # noqa: E402
from rag.rag_pipeline import (  # noqa: E402
    ambiguous_aftab_answer,
    prioritize_project_records,
    source_details_for_chunks,
)
from scraper.semantic_search import query_alias_match_score  # noqa: E402


DATA_FILE = ROOT / "scraper" / "curated_project_records.json"


class ProjectRecordTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records = json.loads(DATA_FILE.read_text(encoding="utf-8"))
        cls.by_id = {record["id"]: record for record in cls.records}

    def test_about_payload_has_public_team_order_and_no_usns(self):
        about = _campus_journey_payload()["about"]
        self.assertEqual(about["creators"], [
            "M Mohammed Safwan", "Mohammed Suhail", "Syed Aftab", "Syed Sahil N",
        ])
        self.assertEqual(about["batch"], "2027")
        self.assertIn("Department of Electrical & Electronics Engineering", about["guide"])
        self.assertNotIn("usn", json.dumps(about).lower())
        self.assertNotIn("4JN23EE", json.dumps(about))

    def test_creator_data_preserves_names_and_exact_usns(self):
        expected = {
            "neobyte_creator_m_mohammed_safwan": ("M Mohammed Safwan", "4JN23EE029"),
            "neobyte_creator_mohammed_suhail": ("Mohammed Suhail", "4JN23EE031"),
            "neobyte_creator_syed_aftab": ("Syed Aftab", "4JN23EE057"),
            "neobyte_creator_syed_sahil_n": ("Syed Sahil N", "4JN23EE058"),
        }
        for record_id, (name, usn) in expected.items():
            with self.subTest(name=name):
                record = self.by_id[record_id]
                self.assertEqual(record["person_name"], name)
                self.assertEqual(record["usn"], usn)
                self.assertIn(usn, record["content"])

    def test_natural_creator_phrasings_route_to_the_roster_without_private_details(self):
        roster = self.by_id["neobyte_project_about"]
        for question in (
            "Who created NeoByte?",
            "Who are the project creators?",
            "Tell me about the NeoByte team.",
            "Who built this campus assistant?",
        ):
            with self.subTest(question=question):
                self.assertGreater(query_alias_match_score(question, roster), 0)
                scoped = prioritize_project_records(question, [roster], self.records)
                self.assertEqual([item["id"] for item in scoped], [roster["id"]])
        self.assertNotIn("4JN23EE", roster["content"])
        self.assertNotIn("Texas Instruments", roster["content"])

    def test_named_creator_queries_select_only_that_person(self):
        cases = (
            ("Who is Syed Aftab?", "neobyte_creator_syed_aftab"),
            ("What is Syed Aftab's USN?", "neobyte_creator_syed_aftab"),
            ("What placements did Syed Aftab get?", "neobyte_creator_syed_aftab"),
            ("Tell me about Mohammed Suhail", "neobyte_creator_mohammed_suhail"),
        )
        for question, expected_id in cases:
            with self.subTest(question=question):
                selected = prioritize_project_records(question, [], self.records)
                self.assertEqual([record["id"] for record in selected], [expected_id])

    def test_aftab_disambiguation_and_context(self):
        self.assertEqual(
            ambiguous_aftab_answer("Who is Aftab?", []),
            "Do you mean Syed Aftab, a NeoByte creator, or Sayed Aftab Ahamed, a JNNCE ISE faculty member?",
        )
        self.assertIsNone(ambiguous_aftab_answer("What is Syed Aftab's USN?", []))
        self.assertIsNone(ambiguous_aftab_answer("Who is lecturer Aftab?", []))
        self.assertIsNone(ambiguous_aftab_answer("Who is Sayed Aftab Ahamed?", []))
        history = [{"role": "user", "content": "Who is Syed Aftab, the NeoByte creator?"}]
        self.assertIsNone(ambiguous_aftab_answer("What is Aftab's USN?", history))

    def test_sahil_and_ti_queries_link_creator_and_placement(self):
        expected = {"neobyte_creator_syed_sahil_n", "neobyte_eee_ti_placement_syed_sahil_n"}
        for question in (
            "Who is Syed Sahil N?",
            "Tell me about Sahil.",
            "Who was selected at Texas Instruments?",
            "What are the recent EEE placements?",
        ):
            with self.subTest(question=question):
                selected = prioritize_project_records(question, [], self.records)
                self.assertEqual({record["id"] for record in selected}, expected)

    def test_eee_placement_query_keeps_department_counts_with_poster_highlight(self):
        board_record = {
            "id": "eee_board_2026_placements",
            "source_type": "curated_department_board",
            "department": "EEE",
            "fact_type": "placements",
            "title": "EEE placement counts by academic year",
            "source": "https://jnnce.ac.in/jnndemo/depteee.html",
            "content": "EEE placement counts by academic year as of 01-04-2026.",
        }
        poster = self.by_id["neobyte_eee_ti_placement_syed_sahil_n"]
        selected = prioritize_project_records(
            "What are the recent EEE placements?",
            [board_record],
            [*self.records, board_record],
        )
        self.assertEqual({item["id"] for item in selected}, {
            "eee_board_2026_placements",
            "neobyte_eee_ti_placement_syed_sahil_n",
            "neobyte_creator_syed_sahil_n",
        })

    def test_poster_claims_and_local_evidence_label_are_exact(self):
        placement = self.by_id["neobyte_eee_ti_placement_syed_sahil_n"]
        self.assertEqual(placement["internship_stipend_inr_per_month"], 45000)
        self.assertEqual(placement["ppo"], "Offer with the highest package")
        self.assertNotIn("₹", str(placement.get("ppo_amount", "")))
        self.assertNotIn("date", placement)
        details = source_details_for_chunks([placement], self.records, "Texas Instruments placement")
        self.assertEqual(details[0]["url"], None)
        self.assertEqual(details[0]["source_label"], "EEE department placement poster supplied by the user")
        self.assertIsNone(SourceReference.model_validate(details[0]).url)

    def test_campus_api_exposes_placement_without_invented_ppo_amount(self):
        highlight = _campus_journey_payload()["eee"]["summary"]["placement_highlight"]
        self.assertEqual(highlight["student_name"], "Syed Sahil N")
        self.assertEqual(highlight["company"], "Texas Instruments")
        self.assertEqual(highlight["selection"], "Layout Intern")
        self.assertEqual(highlight["internship_stipend_inr_per_month"], 45000)
        self.assertEqual(highlight["ppo"], "Offer with the highest package")
        self.assertNotIn("ppo_amount", highlight)

    def test_official_faculty_record_keeps_the_other_aftab_separate(self):
        faculty = self.by_id["jnnce_ise_faculty_sayed_aftab_ahamed"]
        creator = self.by_id["neobyte_creator_syed_aftab"]
        self.assertEqual(faculty["person_name"], "Sayed Aftab Ahamed")
        self.assertEqual(faculty["designation"], "Assistant Professor")
        self.assertEqual(faculty["department"], "Information Science and Engineering")
        self.assertNotIn("4JN23EE057", faculty["content"])
        self.assertNotEqual(faculty["person_name"], creator["person_name"])
        self.assertGreater(query_alias_match_score("Who is the lecturer called Aftab?", faculty), 0)


if __name__ == "__main__":
    unittest.main()
