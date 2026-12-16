"""Offline checks for the opt-in live runner. No credentials or SDK required."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag.llm_client import GroqClientError
from scripts.evaluate_groq_phase01_live import ReviewedCompletions, pipeline_turn


class ReviewGateTests(unittest.TestCase):
    def test_sensitive_requests_stop_before_display_or_approval(self):
        delegate = Mock()
        gate = ReviewedCompletions(delegate)
        with patch("builtins.input") as approve, patch("builtins.print") as display:
            for sample in ("4ZZ99CS001", "student@example.test", "+91 91234 56789"):
                with self.assertRaises(GroqClientError):
                    gate.create(messages=[{"role": "user", "content": sample}])
        approve.assert_not_called()
        display.assert_not_called()
        delegate.create.assert_not_called()

    def test_turn_excludes_review_time_and_clears_previous_prompt_on_local_reply(self):
        delegate = Mock()
        delegate.create.return_value = SimpleNamespace(choices=[])
        gate = ReviewedCompletions(delegate)
        pipeline = Mock()
        pipeline.llm_client.client.chat.completions = gate
        result = SimpleNamespace(answer="OK", source_details=[], selected_chunks=[])

        def answer(*args, **kwargs):
            gate.create(messages=[{"role": "user", "content": "Synthetic"}])
            return result

        pipeline.answer.side_effect = answer
        with patch("builtins.input", return_value="SEND"), patch("builtins.print"), patch(
            "scripts.evaluate_groq_phase01_live.time.perf_counter",
            side_effect=[0, 1, 101, 102, 103, 104, 105],
        ):
            _, elapsed = pipeline_turn(pipeline, "first", "synthetic", conversation_id="test")
            self.assertEqual(elapsed, 3000)
            self.assertEqual(gate.calls[0]["elapsed_ms"], 1000)
            pipeline.answer.side_effect = None
            pipeline.answer.return_value = result
            _, elapsed = pipeline_turn(pipeline, "second", "hello", conversation_id="test")
            self.assertEqual(elapsed, 1000)
            self.assertIsNone(gate.last_payload)
