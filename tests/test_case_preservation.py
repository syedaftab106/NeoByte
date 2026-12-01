"""Regression checks for preserving user/source capitalization and matching safely."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scraper"))

from knowledge_base_builder import normalise_line  # noqa: E402
from rag.prompt import GENERAL_SYSTEM_PROMPT, SYSTEM_PROMPT, build_messages  # noqa: E402


class CasePreservationTests(unittest.TestCase):
    def test_case_insensitive_comparison_key_does_not_change_display_source(self):
        source = "Dr. H.B. Suresh leads the EEE department at JNNCE."
        key = normalise_line(source)
        self.assertEqual(key, "dr. h.b. suresh leads the eee department at jnnce.")
        self.assertEqual(source, "Dr. H.B. Suresh leads the EEE department at JNNCE.")

    def test_prompt_keeps_original_question_and_source_case(self):
        question = "Who is Dr. H.B. Suresh, the HOD of EEE at JNNCE?"
        source = "Dr. H.B. Suresh is Professor & Head of EEE at JNNCE."
        messages = build_messages(question, [{
            "title": "EEE department", "category": "staff", "source": "https://jnnce.ac.in/depteee.html",
            "content": source,
        }])
        user_content = messages[-1]["content"]
        self.assertIn(f"User question: {question}", user_content)
        self.assertIn(source, user_content)
        self.assertIn("Preserve the supplied spelling and", messages[0]["content"])

    def test_both_prompts_default_to_concise_answers_without_unsolicited_extras(self):
        for prompt in (SYSTEM_PROMPT, GENERAL_SYSTEM_PROMPT):
            with self.subTest(prompt=prompt[:40]):
                self.assertIn("Be concise by default across every topic", prompt)
                self.assertIn("one or two", prompt)
                self.assertIn("20-50 words", prompt)
                self.assertIn("unsolicited", prompt)
                self.assertIn("explicitly asks", prompt)


if __name__ == "__main__":
    unittest.main()
