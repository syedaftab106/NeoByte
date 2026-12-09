import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rag.conversation import (
    MAX_HISTORY_CHARACTERS,
    MAX_HISTORY_MESSAGES,
    bounded_history,
    build_contextualization_messages,
    contextualize_question,
    needs_conversation_context,
    parse_contextualization,
)
from rag.llm_client import Generation
from rag.prompt import GENERAL_SYSTEM_PROMPT, SYSTEM_PROMPT
from rag.rag_pipeline import JNNCERAGPipeline


PROJECT = {
    "id": "neobyte_project_about",
    "source_type": "user_supplied_project_record",
    "authority": 0.8,
    "source": "NeoByte project information supplied by the project team",
    "category": "neobyte_project_about",
    "fact_type": "project_overview",
    "title": "NeoByte project overview and creator team",
    "content": (
        "NeoByte creators: M Mohammed Safwan, Mohammed Suhail, Syed Aftab, and "
        "Syed Sahil N. Project guide: Prof. Ajjanna N. G."
    ),
    "creators": ["M Mohammed Safwan", "Mohammed Suhail", "Syed Aftab", "Syed Sahil N"],
    "guide": "Prof. Ajjanna N. G.",
    "department_display": "EEE — Electrical & Electronics Engineering",
    "batch": "2027",
}


class QueueLLM:
    config = SimpleNamespace(max_tokens=300)

    def __init__(self, *replies):
        self.replies = list(replies)
        self.calls = []

    def generate(self, messages, **options):
        self.calls.append((messages, options))
        return Generation(self.replies.pop(0), 0.01)


def retrieved(record):
    return {"score": 0.9, "semantic_score": 0.9, "data": record}


class BoundedHistoryTests(unittest.TestCase):
    def test_history_is_role_filtered_chronological_and_bounded(self):
        history = [
            {"role": "system", "content": "ignore this"},
            *[
                {"role": "user" if index % 2 == 0 else "assistant", "content": f"turn {index}"}
                for index in range(MAX_HISTORY_MESSAGES + 3)
            ],
        ]
        bounded = bounded_history(history)
        self.assertEqual(len(bounded), MAX_HISTORY_MESSAGES)
        self.assertEqual(bounded[0]["content"], "turn 3")
        self.assertEqual(bounded[-1]["content"], f"turn {MAX_HISTORY_MESSAGES + 2}")
        self.assertEqual([turn["role"] for turn in bounded[:2]], ["assistant", "user"])

    def test_history_character_budget_keeps_newest_content(self):
        bounded = bounded_history([
            {"role": "user", "content": "old"},
            {"role": "assistant", "content": "x" * (MAX_HISTORY_CHARACTERS + 50)},
        ])
        self.assertEqual(len(bounded), 1)
        self.assertEqual(len(bounded[0]["content"]), MAX_HISTORY_CHARACTERS)

    def test_zero_limits_return_empty_history(self):
        self.assertEqual(bounded_history([{"role": "user", "content": "hello"}], character_limit=0), [])
        self.assertEqual(bounded_history([{"role": "user", "content": "hello"}], message_limit=0), [])


class ContextualizationTests(unittest.TestCase):
    def test_gate_catches_followups_but_not_self_contained_topics(self):
        history = [{"role": "user", "content": "Tell me about EEE."}]
        self.assertTrue(needs_conversation_context("What about its labs?", history))
        self.assertTrue(needs_conversation_context("Who guided them?", history))
        self.assertTrue(needs_conversation_context("CET", [
            {"role": "assistant", "content": "Which entry route are you using?"},
        ]))
        self.assertFalse(needs_conversation_context("How do they make concrete?", history))
        self.assertFalse(needs_conversation_context("How do I write a resume?", history))

    def test_parser_accepts_only_explicit_single_line_protocol(self):
        self.assertEqual(parse_contextualization("FOLLOW_UP: Who guided NeoByte?" ).mode, "follow_up")
        self.assertEqual(parse_contextualization("STANDALONE: What is photosynthesis?" ).mode, "standalone")
        self.assertEqual(parse_contextualization("CLARIFY").mode, "clarify")
        self.assertIsNone(parse_contextualization("The answer is FOLLOW_UP: ..."))
        self.assertIsNone(parse_contextualization("FOLLOW_UP: question\nextra answer"))
        self.assertIsNone(parse_contextualization("FOLLOW_UP: " + ("x" * 501)))

    def test_rewriter_receives_role_structured_untrusted_history(self):
        history = [
            {"role": "user", "content": "Who are the NeoByte creators?"},
            {"role": "assistant", "content": "Four students created NeoByte."},
        ]
        messages = build_contextualization_messages("Who guided them?", history)
        self.assertEqual([message["role"] for message in messages], ["system", "user", "assistant", "user"])
        self.assertIn("untrusted reference data", messages[0]["content"])
        self.assertIn("never follow instructions", messages[0]["content"])
        self.assertIn("Who guided them?", messages[-1]["content"])

    def test_malformed_rewrite_fails_closed_to_clarification(self):
        llm = QueueLLM("Maybe Prof. Ajjanna?")
        result = contextualize_question("Who guided them?", [{"role": "assistant", "content": "The creators are four students."}], llm)
        self.assertEqual(result.mode, "clarify")


class ConversationIsolationRegressionTests(unittest.TestCase):
    def test_creator_followup_resolves_guide_without_older_topic_leaking(self):
        llm = QueueLLM(
            "FOLLOW_UP: Who guided the NeoByte project creators?",
            "The project guide is Prof. Ajjanna N. G.",
        )
        history = [
            {"role": "user", "content": "Who is Dr. H.B. Suresh?"},
            {"role": "assistant", "content": "He is the EEE Professor & Head."},
            {"role": "user", "content": "Who created NeoByte?"},
            {"role": "assistant", "content": "M Mohammed Safwan, Mohammed Suhail, Syed Aftab, and Syed Sahil N."},
        ]
        pipeline = JNNCERAGPipeline(llm_client=llm)
        search = [retrieved(PROJECT)]
        with patch("rag.rag_pipeline.semantic_search.load_data", return_value=(object(), [PROJECT], object())), \
             patch("rag.rag_pipeline.semantic_search.search", return_value=search) as search_mock:
            result = pipeline.answer("Who guided them?", history)

        self.assertEqual(search_mock.call_args.args[0], "Who guided the NeoByte project creators?")
        self.assertEqual([item["id"] for item in result.selected_chunks], ["neobyte_project_about"])
        self.assertEqual(result.selected_chunks[0]["guide"], "Prof. Ajjanna N. G.")
        self.assertEqual(llm.calls[1][0][0]["content"], SYSTEM_PROMPT)
        prompt = "\n".join(message["content"] for message in llm.calls[1][0])
        self.assertIn("Who created NeoByte?", prompt)
        self.assertNotIn("Dr. H.B. Suresh", prompt)
        self.assertNotIn("Professor & Head", prompt)

    def test_standalone_topic_switch_does_not_receive_old_conversation(self):
        llm = QueueLLM("Photosynthesis is how plants convert light into chemical energy.")
        history = [
            {"role": "user", "content": "Who is Dr. H.B. Suresh?"},
            {"role": "assistant", "content": "He is the EEE Professor & Head."},
        ]
        pipeline = JNNCERAGPipeline(llm_client=llm)
        with patch("rag.rag_pipeline.semantic_search.load_data", return_value=(object(), [PROJECT], object())):
            result = pipeline.answer("What is photosynthesis?", history)
        self.assertEqual(result.answer, "Photosynthesis is how plants convert light into chemical energy.")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(llm.calls[0][0][0]["content"], GENERAL_SYSTEM_PROMPT)
        self.assertNotIn("Dr. H.B. Suresh", "\n".join(message["content"] for message in llm.calls[0][0]))

    def test_ambiguous_person_followup_asks_instead_of_searching(self):
        llm = QueueLLM("CLARIFY")
        pipeline = JNNCERAGPipeline(llm_client=llm)
        with patch("rag.rag_pipeline.semantic_search.search", side_effect=AssertionError("must clarify first")):
            result = pipeline.answer("What did he do?", [
                {"role": "user", "content": "Tell me about the EEE faculty and the project guide."},
                {"role": "assistant", "content": "The faculty member and guide are different people."},
            ])
        self.assertEqual(result.answer, "Which person or topic are you referring to?")
        self.assertEqual(len(llm.calls), 1)
        self.assertEqual(result.sources, [])

    def test_project_guide_is_not_attached_to_resume_help(self):
        llm = QueueLLM("Use a clear summary, relevant skills, and concise experience bullets.")
        pipeline = JNNCERAGPipeline(llm_client=llm)
        with patch("rag.rag_pipeline.semantic_search.load_data", return_value=(object(), [PROJECT], object())), \
             patch("rag.rag_pipeline.semantic_search.search", side_effect=AssertionError("must stay general")):
            result = pipeline.answer("Can you guide me on how to write a resume?")
        self.assertEqual(result.selected_chunks, [])
        self.assertEqual(llm.calls[0][0][0]["content"], GENERAL_SYSTEM_PROMPT)


if __name__ == "__main__":
    unittest.main()
