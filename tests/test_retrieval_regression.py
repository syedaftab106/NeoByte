"""Retrieval remains local/server-side and exposes evidence from the old index."""

import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scraper"))

import semantic_search  # noqa: E402
from rag.llm_client import Generation  # noqa: E402
from rag.rag_pipeline import JNNCERAGPipeline, select_context, source_details_for_chunks  # noqa: E402


CASES = [
    ("who is the hod of eee", "depteee.html", "suresh"),
    ("who is the hod of cse", "deptcse.html", "jalesh"),
    ("who is the hod of ece", "deptece.html", "hod"),
    ("what is the intake for eee", "depteee.html", "intake"),
    ("what is the student strength of eee", "depteee.html", "249"),
    ("how can i contact the hod of eee", "contact.html", "hod_eee@jnnce.ac.in"),
    ("how can i contact the hod of ise", "contact.html", "hod_ise@jnnce.ac.in"),
    ("who is the principal", "principal.html", "dr. y. vijaya kumar"),
    ("when are the admissions happening", "admission", "2026"),
    ("who is k b veeresha", "depteee.html", "veeresha"),
]


class RetrievalRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index, cls.metadata, cls.model = semantic_search.load_data()

    def test_faiss_and_metadata_integrity(self):
        self.assertEqual(self.index.ntotal, len(self.metadata))
        get_dimension = getattr(self.model, "get_embedding_dimension", None)
        if get_dimension is None:
            get_dimension = self.model.get_sentence_embedding_dimension
        self.assertEqual(self.index.d, get_dimension())

    def test_unpublished_cutoffs_never_use_rank_holders_or_intake_as_evidence(self):
        llm = Mock()
        pipeline = JNNCERAGPipeline(llm_client=llm)
        pipeline.index, pipeline.metadata, pipeline.embedding_model = self.index, self.metadata, self.model
        for question in (
            "What is the official EEE cutoff for 2027?",
            "What is the exact EEE cutoff rank for JNNCE's 2028 admission cycle?",
        ):
            reply = pipeline.answer(question)
            self.assertIn("couldn’t find a reliable answer", reply.answer)
            self.assertFalse(reply.source_details)
            self.assertFalse(reply.selected_chunks)
        llm.generate.assert_not_called()

    def test_route_student_support_and_department_intake_to_matching_records(self):
        llm = Mock()
        llm.generate.return_value = Generation("Mock answer", 0)
        pipeline = JNNCERAGPipeline(llm_client=llm)
        pipeline.index, pipeline.metadata, pipeline.embedding_model = self.index, self.metadata, self.model
        for question, expected in (
            ("How can a student report ragging or get help?", "student_parent_anti_ragging"),
            ("What is the intake of CSE?", "student_parent_2026_ug_programmes"),
            ("Is there a hostel at JNNCE?", "student_parent_hostel"),
        ):
            reply = pipeline.answer(question)
            self.assertEqual(reply.selected_chunks[0]["id"], expected)
            self.assertTrue(reply.source_details)
        with patch.object(semantic_search, "build_department_catalog", wraps=semantic_search.build_department_catalog) as catalog:
            hits = semantic_search.search("Tell me about CSE intake", self.index, self.metadata, self.model)
            self.assertTrue(hits)
            self.assertFalse(any(row["data"].get("department") == "EEE" for row in hits))
            catalog.assert_called_once()

    def test_curated_eee_board_records_are_loaded_without_rewriting_source_artifacts(self):
        ids = {item.get("id") for item in self.metadata}
        self.assertTrue({
            "eee_board_2026_established",
            "eee_board_2026_hod",
            "eee_board_2026_intake",
            "eee_board_2026_student_strength",
        }.issubset(ids))
        intake = next(item for item in self.metadata if item.get("id") == "eee_board_2026_intake")
        self.assertEqual(intake["data_as_of"], "2026-04-01")
        self.assertEqual(intake["source_type"], "curated_department_board")

    def test_natural_eee_people_queries_retrieve_complete_rosters(self):
        expected_faculty = {
            item["person_name"] for item in self.metadata
            if item.get("source_type") == "curated_department_board"
            and item.get("department") == "EEE"
            and item.get("staff_group") == "faculty"
        }
        for query in ("EEE teachers", "electrical faculty", "who teaches in EEE"):
            with self.subTest(query=query):
                results = semantic_search.search(query, self.index, self.metadata, self.model)
                retrieved_names = {
                    row["data"]["person_name"] for row in results
                    if row["data"].get("staff_group") == "faculty"
                }
                self.assertEqual(retrieved_names, expected_faculty)
                context = select_context(results, query, self.metadata)
                context_names = {
                    item["person_name"] for item in context
                    if item.get("staff_group") == "faculty"
                }
                self.assertEqual(context_names, expected_faculty)

    def test_natural_eee_topic_queries_find_dated_board_records(self):
        cases = (
            ("EEE labs", "eee_board_2026_laboratories"),
            ("electrical labs", "eee_board_2026_laboratories"),
            ("What faculty strength does EEE have?", "eee_board_2026_faculty_strength"),
            ("How many technical staff are in EEE?", "eee_board_2026_technical_staff_strength"),
            ("boys and girls in EEE", "eee_board_2026_student_strength"),
            ("How many computers and laptops are in electrical?", "eee_board_2026_e_facilities"),
            ("What research has EEE awarded?", "eee_board_2026_research_centre"),
            ("How many ISTE STTP and ATAL workshops were conducted?", "eee_board_2026_workshops"),
            ("What student forums does EEE have?", "eee_board_2026_student_forums"),
            ("EEE placement numbers from 2017", "eee_board_2026_placements"),
            ("What software is used in EEE?", "eee_board_2026_software"),
            ("How many MoUs does EEE have?", "eee_board_2026_mou"),
            ("How many books are in the EEE library?", "eee_board_2026_library"),
            ("How many national and international journal papers?", "eee_board_2026_journal_papers"),
            ("What grants were received by EEE?", "eee_board_2026_grants"),
            ("What services does the EEE department render?", "eee_board_2026_services"),
            ("who is the foreman in EEE", "eee_board_2026_technical_01_chandrashekhara"),
        )
        for query, expected_id in cases:
            with self.subTest(query=query):
                results = semantic_search.search(query, self.index, self.metadata, self.model)
                self.assertIn(expected_id, {row["data"].get("id") for row in results})

    def test_requested_queries_retrieve_matching_evidence(self):
        failures = []
        for query, expected_source, evidence in CASES:
            results = semantic_search.search(query, self.index, self.metadata, self.model)
            matching = [
                row["data"] for row in results
                if expected_source in row["data"].get("source", "").lower()
                and evidence in row["data"].get("content", "").lower()
            ]
            if not matching:
                failures.append(query)
        self.assertEqual(failures, [], f"No matching indexed evidence for: {failures}")

    def test_2026_27_be_programme_query_returns_current_record_and_page_citation(self):
        query = "Which BE programmes are offered for 2026-27?"
        results = semantic_search.search(query, self.index, self.metadata, self.model)
        selected = select_context(results, query, self.metadata)
        current_record = next(
            (item for item in selected if item.get("id") == "student_parent_2026_ug_programmes"),
            None,
        )

        self.assertIsNotNone(current_record)
        self.assertIn("Robotics and Artificial Intelligence (RAI) 60", current_record["content"])
        citations = source_details_for_chunks(selected, self.metadata)
        citation = next(
            (item for item in citations if item["url"].endswith("/ug.html")),
            None,
        )
        self.assertIsNotNone(citation)
        self.assertEqual(citation["domain"], "jnnce.ac.in")
        self.assertEqual(citation["title"], "UNDER GRADUATE PROGRAMME")
        self.assertEqual(citation["status"], "available")

    def test_fee_and_department_retrieval_citations_match_indexed_official_pages(self):
        for query, expected_source in (
            ("What is the BE CET fee structure?", "ug.html"),
            ("What laboratories does EEE have?", "depteee.html"),
        ):
            with self.subTest(query=query):
                results = semantic_search.search(query, self.index, self.metadata, self.model)
                selected = select_context(results, query, self.metadata)
                citations = source_details_for_chunks(selected, self.metadata)
                matched = [item for item in citations if item["url"].endswith(expected_source)]
                self.assertTrue(matched, f"No {expected_source} citation returned for {query}")
                self.assertTrue(all(item["url"].startswith("https://") for item in matched))
                self.assertTrue(all(item["domain"] == "jnnce.ac.in" for item in matched))
                self.assertTrue(all(item["title"] and not item["title"].startswith("JNNCE |") for item in matched))
                self.assertTrue(all(item["status"] == "available" for item in matched))


if __name__ == "__main__":
    unittest.main()
