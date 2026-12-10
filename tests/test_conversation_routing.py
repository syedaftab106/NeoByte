import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag.llm_client import Generation
from rag.prompt import GENERAL_SYSTEM_PROMPT, SYSTEM_PROMPT
from rag.rag_pipeline import (
    JNNCERAGPipeline,
    asks_about_neobyte_guide,
    is_neobyte_creator_query,
    latest_exchange,
    needs_conversation_context,
    neobyte_guide_follow_up_record,
)


PROJECT_OVERVIEW = {
    "id": "neobyte_project_about",
    "source_type": "user_supplied_project_record",
    "authority": 0.8,
    "source": "NeoByte project information supplied by the project team",
    "category": "neobyte_project_about",
    "fact_type": "project_overview",
    "title": "NeoByte project overview and creator team",
    "content": (
        "NeoByte is a JNNCE campus assistant. NeoByte creators: M Mohammed Safwan, "
        "Mohammed Suhail, Syed Aftab, and Syed Sahil N. Department: EEE — Electrical "
        "& Electronics Engineering. Batch: 2027."
    ),
    "creators": ["M Mohammed Safwan", "Mohammed Suhail", "Syed Aftab", "Syed Sahil N"],
    "guide": "Prof. Ajjanna N. G.",
    "department_display": "EEE — Electrical & Electronics Engineering",
    "batch": "2027",
}

SURESH_RECORD = {
    "id": "eee_board_2026_hod",
    "source_type": "curated_department_board",
    "authority": 1,
    "source": "https://jnnce.ac.in/jnndemo/depteee.html",
    "category": "eee_faculty",
    "fact_type": "hod",
    "title": "EEE faculty: Dr. H.B. Suresh — Professor & Head",
    "person_name": "Dr. H.B. Suresh",
    "department": "EEE",
    "designation": "Professor & Head",
    "qualification": "M.E., Ph.D.",
    "content": "Dr. H.B. Suresh is the Professor & Head of EEE. Qualification: M.E., Ph.D.",
    "data_as_of": "2026-04-01",
}


class FakeLLM:
    config = SimpleNamespace(max_tokens=300)

    def __init__(self, replies=None):
        self.calls = []
        self.replies = list(replies or [])

    def generate(self, messages, **options):
        self.calls.append((messages, options))
        reply = self.replies.pop(0) if self.replies else "Stubbed answer."
        return Generation(reply, 0.01)


def retrieved(record):
    return {"score": 0.9, "semantic_score": 0.9, "data": record}


class ConversationRoutingTests(unittest.TestCase):
    def test_latest_exchange_excludes_older_people_and_topics(self):
        history = [
            {"role": "user", "content": "Who is Ajjanna?"},
            {"role": "assistant", "content": "Prof. Ajjanna is listed as EEE faculty."},
            {"role": "user", "content": "What is the EEE intake?"},
            {"role": "assistant", "content": "The sanctioned intake is 60."},
        ]
        self.assertEqual(latest_exchange(history), history[-2:])

    def test_follow_up_forms_keep_the_latest_exchange(self):
        recent = [
            {"role": "user", "content": "Which entry route should I use?"},
            {"role": "assistant", "content": "Which route are you applying through?"},
        ]
        for question in (
            "How much?", "When?", "Where?", "Why?", "How?", "What?",
            "What about fees?", "And the hostel?", "How about CET?", "Then what?",
        ):
            with self.subTest(question=question):
                self.assertTrue(needs_conversation_context(question, recent))

    def test_complete_new_questions_are_not_rewritten_after_a_previous_prompt(self):
        clarification = [{
            "role": "assistant",
            "content": "Which person or topic are you referring to?",
        }]
        ordinary_prompt = [{
            "role": "assistant",
            "content": "How can I help you today?",
        }]
        for question in (
            "What is EEE?",
            "Who is Aftab?",
            "What are the fees?",
            "How does CET work?",
            "Tell me about admissions.",
        ):
            with self.subTest(question=question):
                self.assertFalse(needs_conversation_context(question, clarification))
                self.assertFalse(needs_conversation_context(question, ordinary_prompt))
        self.assertTrue(needs_conversation_context("The guide.", clarification))

    def test_standalone_general_question_does_not_inherit_a_person_topic(self):
        recent = [
            {"role": "user", "content": "Who is Dr. H.B. Suresh?"},
            {"role": "assistant", "content": "He is the EEE Professor & Head."},
        ]
        self.assertFalse(needs_conversation_context("How do they make concrete?", recent))
        self.assertFalse(needs_conversation_context("How did they develop machine learning?", recent))
        self.assertTrue(needs_conversation_context("What technologies do they use?", recent))
        self.assertFalse(needs_conversation_context("How do I write a resume?", recent))

    def test_creator_intent_does_not_claim_other_ai_products(self):
        self.assertTrue(is_neobyte_creator_query("Who created you?"))
        self.assertTrue(is_neobyte_creator_query("Who created it? Project details"))
        self.assertFalse(is_neobyte_creator_query("Who created ChatGPT?"))
        self.assertFalse(is_neobyte_creator_query("Who built Gemini?"))

    def test_general_request_to_guide_user_does_not_route_to_project_guide(self):
        self.assertIsNone(asks_about_neobyte_guide(
            "Can you guide me on how to write a resume?", [PROJECT_OVERVIEW]
        ))
        self.assertIsNotNone(asks_about_neobyte_guide(
            "He guided you in your creation, right?", [PROJECT_OVERVIEW]
        ))

    def test_more_about_faculty_does_not_add_unasked_project_guide_fact(self):
        faculty_only_history = [
            {"role": "user", "content": "Who is Prof. Ajjanna?"},
            {"role": "assistant", "content": "He is listed as EEE faculty."},
        ]
        self.assertIsNone(neobyte_guide_follow_up_record(
            "What more has he done?", faculty_only_history, [PROJECT_OVERVIEW]
        ))
        explicit_guide_history = [
            {"role": "user", "content": "Did Prof. Ajjanna guide NeoByte?"},
            {"role": "assistant", "content": "NeoByte's project information lists him as its project guide."},
        ]
        self.assertIsNotNone(neobyte_guide_follow_up_record(
            "What more has he done?", explicit_guide_history, [PROJECT_OVERVIEW]
        ))

    def test_project_details_follow_up_uses_the_supplied_creator_record(self):
        llm = FakeLLM([
            "FOLLOW_UP: Who created the NeoByte project?",
            "NeoByte was created by M Mohammed Safwan, Mohammed Suhail, Syed Aftab, and Syed Sahil N.",
        ])
        pipeline = JNNCERAGPipeline(llm_client=llm)
        history = [
            {"role": "user", "content": "Project details"},
            {"role": "assistant", "content": "NeoByte is a campus assistant project."},
        ]
        with patch(
            "rag.rag_pipeline.semantic_search.load_data",
            return_value=(object(), [PROJECT_OVERVIEW], object()),
        ), patch("rag.rag_pipeline.semantic_search.search", return_value=[retrieved(PROJECT_OVERVIEW)]):
            result = pipeline.answer("who created it", history=history)

        self.assertEqual([item["id"] for item in result.selected_chunks], ["neobyte_project_about"])
        self.assertEqual(llm.calls[0][1]["temperature"], 0)
        self.assertEqual(llm.calls[0][1]["max_tokens"], 96)
        self.assertIn("who created it", "\n".join(message["content"] for message in llm.calls[0][0]))
        self.assertEqual(llm.calls[1][0][0]["content"], SYSTEM_PROMPT)
        prompt = "\n".join(message["content"] for message in llm.calls[1][0])
        self.assertIn("Project details", prompt)
        self.assertIn("M Mohammed Safwan", prompt)
        self.assertIn("Mohammed Suhail", prompt)
        self.assertIn("Syed Aftab", prompt)
        self.assertIn("Syed Sahil N", prompt)
        self.assertNotIn("Shreya R", prompt)
        self.assertNotIn("Ananya P", prompt)

    def test_general_resume_guidance_never_routes_to_project_guide_record(self):
        self.assertIsNone(asks_about_neobyte_guide(
            "Can you guide me on how to write a resume?", [PROJECT_OVERVIEW]
        ))
        pipeline = JNNCERAGPipeline(llm_client=FakeLLM(["Here is a concise resume outline."]))
        with patch(
            "rag.rag_pipeline.semantic_search.load_data",
            return_value=(object(), [PROJECT_OVERVIEW], object()),
        ), patch("rag.rag_pipeline.semantic_search.search", side_effect=AssertionError("should remain general")):
            result = pipeline.answer("Can you guide me on how to write a resume?")
        self.assertEqual(result.selected_chunks, [])

    def test_plural_creator_follow_up_uses_team_batch_and_department(self):
        llm = FakeLLM([
            "FOLLOW_UP: What batch and department are the NeoByte creators from?",
            "The NeoByte creators are from Batch 2027 in EEE (Electrical & Electronics Engineering).",
        ])
        pipeline = JNNCERAGPipeline(llm_client=llm)
        history = [
            {"role": "user", "content": "the creators"},
            {"role": "assistant", "content": "NeoByte creators: M Mohammed Safwan, Mohammed Suhail, Syed Aftab, Syed Sahil N."},
        ]
        with patch(
            "rag.rag_pipeline.semantic_search.load_data",
            return_value=(object(), [PROJECT_OVERVIEW], object()),
        ), patch("rag.rag_pipeline.semantic_search.search", return_value=[retrieved(PROJECT_OVERVIEW)]):
            result = pipeline.answer("what batch were they", history=history)
        self.assertIn("Batch 2027", result.answer)
        self.assertIn("EEE (Electrical & Electronics Engineering)", result.answer)
        self.assertEqual([item["id"] for item in result.selected_chunks], ["neobyte_project_about"])

    def test_punctuated_eee_faculty_name_uses_exact_current_board_record(self):
        llm = FakeLLM()
        pipeline = JNNCERAGPipeline(llm_client=llm)
        with patch(
            "rag.rag_pipeline.semantic_search.load_data",
            return_value=(object(), [SURESH_RECORD], object()),
        ), patch("rag.rag_pipeline.semantic_search.search", side_effect=AssertionError("semantic search should not be needed")):
            result = pipeline.answer("about EEE faculty: Dr. H.B. Suresh")
        self.assertEqual([item["id"] for item in result.selected_chunks], ["eee_board_2026_hod"])
        self.assertEqual(result.sources, ["https://jnnce.ac.in/jnndemo/depteee.html"])
        self.assertEqual(llm.calls[0][0][0]["content"], SYSTEM_PROMPT)

    def test_unknown_jnnce_fact_does_not_fall_through_to_unfounded_generation(self):
        llm = FakeLLM()
        pipeline = JNNCERAGPipeline(llm_client=llm)
        irrelevant = {
            "score": 0.9,
            "semantic_score": 0.05,
            "data": {
                "id": "unrelated", "title": "General page", "category": "general",
                "source": "https://jnnce.ac.in/unrelated.html", "content": "Unrelated text.",
            },
        }
        with patch(
            "rag.rag_pipeline.semantic_search.load_data",
            return_value=(object(), [SURESH_RECORD], object()),
        ), patch("rag.rag_pipeline.semantic_search.search", return_value=[irrelevant]):
            result = pipeline.answer("What is the latest EEE ranking for 2027?")
        self.assertIn("couldn’t find a reliable answer", result.answer.casefold())
        self.assertEqual(llm.calls, [])
        self.assertEqual(result.sources, [])

    def test_general_follow_up_keeps_non_jnnce_referent_without_guessing_person(self):
        llm = FakeLLM([
            "FOLLOW_UP: What did OpenAI build?",
            "OpenAI built ChatGPT.",
        ])
        pipeline = JNNCERAGPipeline(llm_client=llm)
        history = [
            {"role": "user", "content": "Who created ChatGPT?"},
            {"role": "assistant", "content": "OpenAI created ChatGPT."},
        ]
        with patch(
            "rag.rag_pipeline.semantic_search.load_data",
            return_value=(object(), [PROJECT_OVERVIEW], object()),
        ):
            result = pipeline.answer("What did they build?", history=history)
        self.assertEqual(result.selected_chunks, [])
        self.assertEqual(llm.calls[1][0][0]["content"], GENERAL_SYSTEM_PROMPT)
        self.assertIn("OpenAI created ChatGPT", "\n".join(m["content"] for m in llm.calls[1][0]))

    def test_new_general_question_ignores_the_previous_jnnce_person(self):
        llm = FakeLLM()
        pipeline = JNNCERAGPipeline(llm_client=llm)
        history = [
            {"role": "user", "content": "Who is Dr. H.B. Suresh?"},
            {"role": "assistant", "content": "He is the EEE Professor & Head."},
        ]
        with patch(
            "rag.rag_pipeline.semantic_search.load_data",
            return_value=(object(), [SURESH_RECORD, PROJECT_OVERVIEW], object()),
        ):
            result = pipeline.answer("How do I write a resume?", history=history)
        self.assertEqual(result.selected_chunks, [])
        self.assertEqual(llm.calls[0][0][0]["content"], GENERAL_SYSTEM_PROMPT)
        prompt = "\n".join(message["content"] for message in llm.calls[0][0])
        self.assertNotIn("Dr. H.B. Suresh", prompt)


if __name__ == "__main__":
    unittest.main()
