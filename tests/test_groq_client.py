import logging
import os
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from rag.llm_client import (
    DEFAULT_MODEL,
    GroqClientError,
    GroqConfig,
    GroqConfigurationError,
    GroqLLMClient,
)


def response(text="Grounded answer"):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=20, completion_tokens=8),
    )


class FakeCompletions:
    def __init__(self, actions):
        self.actions = list(actions)
        self.calls = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        action = self.actions.pop(0)
        if isinstance(action, Exception):
            raise action
        return action


class FakeStatusError(Exception):
    def __init__(self, status_code):
        self.status_code = status_code
        self.response = SimpleNamespace(headers={})


class GroqClientTests(unittest.TestCase):
    def setUp(self):
        self.config = GroqConfig(api_key="test-secret", max_retries=2)

    def client(self, actions):
        completions = FakeCompletions(actions)
        return GroqLLMClient(
            config=self.config,
            client=SimpleNamespace(chat=SimpleNamespace(completions=completions)),
        ), completions

    def test_missing_api_key_fails_clearly(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            with self.assertRaisesRegex(GroqConfigurationError, "GROQ_API_KEY"):
                GroqConfig.from_env()

    def test_rewrite_and_answer_keep_student_names_local_and_do_not_share_labels(self):
        client, completions = self.client([
            response("FOLLOW_UP: Who guided [Student_1]?"),
            response("[Student_1] is a creator."),
            response("[Student_1]"),
        ])
        self.assertNotIn(self.config.api_key, repr(self.config))
        with patch("rag.privacy.student_names", return_value=re.compile("Sample Person")):
            messages = [{"role": "user", "content": "Sample Person 4ZZ99CS001"}]
            self.assertEqual(client.generate(messages).text, "FOLLOW_UP: Who guided Sample Person?")
            self.assertEqual(client.generate(messages).text, "Sample Person is a creator.")
            self.assertEqual(client.generate([]).text, "[Student_1]")
        self.assertNotIn("Sample Person", str(completions.calls))
        self.assertNotIn("4ZZ99CS001", str(completions.calls))
        self.assertIn("[Student_1]", str(completions.calls))

    def test_current_default_model_is_selected(self):
        self.assertEqual(DEFAULT_MODEL, "openai/gpt-oss-20b")

    def test_default_response_budget_is_bounded(self):
        with patch.dict(os.environ, {"GROQ_API_KEY": "test-secret"}, clear=True):
            config = GroqConfig.from_env()
        self.assertEqual(config.max_tokens, 300)

    def test_successful_mocked_response(self):
        client, completions = self.client([response("  The intake is 60.  ")])
        result = client.generate([{"role": "user", "content": "intake?"}])
        self.assertEqual(result.text, "The intake is 60.")
        self.assertEqual(result.prompt_tokens, 20)
        self.assertEqual(completions.calls[0]["model"], DEFAULT_MODEL)

    def test_429_is_retried_then_succeeds(self):
        client, completions = self.client([FakeStatusError(429), response()])
        with patch("rag.llm_client.time.sleep"):
            result = client.generate([])
        self.assertEqual(result.text, "Grounded answer")
        self.assertEqual(len(completions.calls), 2)

    def test_5xx_is_retried_then_succeeds(self):
        client, completions = self.client([FakeStatusError(503), response()])
        with patch("rag.llm_client.time.sleep"):
            result = client.generate([])
        self.assertEqual(result.text, "Grounded answer")
        self.assertEqual(len(completions.calls), 2)

    def test_exhausted_429_has_safe_error_and_logs_no_key(self):
        client, _ = self.client([FakeStatusError(429)] * 3)
        with self.assertLogs("rag.llm_client", level=logging.WARNING) as captured:
            with patch("rag.llm_client.time.sleep"):
                with self.assertRaisesRegex(GroqClientError, "rate limit"):
                    client.generate([])
        self.assertNotIn("test-secret", "\n".join(captured.output))

    def test_malformed_response_fails_cleanly(self):
        client, _ = self.client([response("")])
        with self.assertRaisesRegex(GroqClientError, "empty or malformed"):
            client.generate([])

    def test_missing_response_fields_are_reported_as_malformed(self):
        client, _ = self.client([SimpleNamespace(choices=[])])
        with self.assertRaisesRegex(GroqClientError, "malformed response"):
            client.generate([])

    def test_invalid_key_error_is_safe(self):
        client, _ = self.client([FakeStatusError(401)])
        with self.assertRaisesRegex(GroqClientError, "credentials") as raised:
            client.generate([])
        self.assertNotIn("test-secret", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
