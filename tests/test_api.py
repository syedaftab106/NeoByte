import unittest
import io
import os
import wave
from concurrent.futures import ThreadPoolExecutor
from threading import Event
from types import SimpleNamespace
from unittest import mock

from fastapi.testclient import TestClient

from api.main import MAX_AUDIO_BYTES, _load_campus_records, create_app
from rag.llm_client import Generation
from rag.rag_pipeline import JNNCERAGPipeline


class FakePipeline:
    def answer(self, question, history=None, *, conversation_id=None, request_id=None):
        self.history = history or []
        self.histories = getattr(self, "histories", []) + [self.history]
        self.conversation_id = conversation_id
        self.request_id = request_id
        return SimpleNamespace(
            answer="The EEE sanctioned intake is 60.",
            sources=["https://jnnce.ac.in/jnndemo/depteee.html"],
            retrieved_chunks=[{}, {}, {}],
            selected_chunks=[{}],
        )


def sample_wav():
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(b"\x00\x00")
    return buffer.getvalue()


class ApiTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(create_app(lambda: FakePipeline()))

    def test_health(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"status": "ok"})

    def test_cors_preflight_allows_only_configured_frontend_origin(self):
        origin = "https://neobyte-preview.vercel.app"
        with mock.patch.dict(os.environ, {"CORS_ALLOWED_ORIGINS": origin}):
            client = TestClient(create_app(lambda: FakePipeline()))
            response = client.options("/api/v1/config", headers={
                "Origin": origin,
                "Access-Control-Request-Method": "GET",
                "Access-Control-Request-Headers": "content-type",
            })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["access-control-allow-origin"], origin)

    def test_eee_summary_and_people_list_use_recalculated_faculty_roster(self):
        _load_campus_records.cache_clear()
        response = self.client.get("/api/v1/campus/journeys")
        self.assertEqual(response.status_code, 200)
        eee = response.json()["eee"]
        faculty = [
            record for record in eee["records"]
            if record["details"].get("staff_group") == "faculty"
        ]
        people = [
            record for record in eee["records"]
            if record["category"] in {"eee_faculty", "eee_technical_staff", "eee_supporting_staff"}
        ]
        self.assertEqual(eee["summary"]["faculty_count"], 11)
        self.assertEqual(eee["summary"]["faculty_strength"], {
            "Professors": 2,
            "Assoc. Professors": 1,
            "Asst. Professors": 8,
        })
        self.assertEqual(len(faculty), 11)
        self.assertEqual(len(people), 20)
        self.assertEqual(eee["summary"]["total_student_strength"], 249)

    def test_public_config_never_returns_backend_secrets(self):
        response = self.client.get("/api/v1/config")
        self.assertEqual(response.status_code, 200)
        body = response.text.lower()
        self.assertNotIn("groq_api_key", body)
        self.assertNotIn("test-secret", body)

    def test_api_responses_have_security_headers_and_are_not_cached(self):
        response = self.client.get("/api/v1/config")
        self.assertEqual(response.headers["x-content-type-options"], "nosniff")
        self.assertEqual(response.headers["x-frame-options"], "DENY")
        self.assertEqual(response.headers["referrer-policy"], "strict-origin-when-cross-origin")
        self.assertEqual(response.headers["permissions-policy"], "camera=(self), microphone=(self), geolocation=()")
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_chat_returns_answer_sources_and_counts(self):
        response = self.client.post("/api/v1/chat", json={"question": "What is EEE intake?"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "The EEE sanctioned intake is 60.")
        self.assertEqual(response.json()["sources"], ["https://jnnce.ac.in/jnndemo/depteee.html"])
        self.assertEqual(response.json()["retrieved_count"], 3)
        self.assertEqual(response.json()["selected_count"], 1)
        self.assertEqual(response.json()["source_details"], [])

    def test_empty_question_is_rejected(self):
        response = self.client.post("/api/v1/chat", json={"question": "   "})
        self.assertEqual(response.status_code, 422)

    def test_public_guides_and_validation_errors_do_not_return_private_inputs(self):
        guide = self.client.get("/api/v1/campus/journeys")
        self.assertEqual(guide.status_code, 200)
        self.assertNotIn('"usn"', guide.text.lower())
        self.assertNotRegex(guide.text, r"(?i)4JN\d{2}[A-Z]{2,3}\d{3}")
        invalid = self.client.post("/api/v1/chat", json={"question": "private-input" * 200})
        self.assertEqual(invalid.status_code, 422)
        self.assertNotIn("private-input", invalid.text)
        self.assertEqual(invalid.headers["cache-control"], "no-store")

    def test_size_limit_applies_to_chunked_bodies_before_parsing(self):
        with mock.patch("api.main.MAX_JSON_BYTES", 64):
            response = self.client.post(
                "/api/v1/chat", headers={"Content-Type": "application/json"},
                content=iter([b" " * 64, b'{"question":"hello"}']),
            )
        self.assertEqual(response.status_code, 413)
        self.assertEqual(response.headers["cache-control"], "no-store")

    def test_config_rejects_wildcard_origins_and_reports_invalid_voice(self):
        with mock.patch.dict(os.environ, {"CORS_ALLOWED_ORIGINS": "*"}):
            with self.assertRaisesRegex(ValueError, "exact"):
                create_app()
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": "dummy", "GROQ_TTS_VOICE": "invalid"}):
            self.assertFalse(self.client.get("/api/v1/config").json()["server_speech_configured"])

    def test_concurrent_cold_start_loads_one_knowledge_base(self):
        entered, release = Event(), Event()
        def load():
            entered.set()
            release.wait(timeout=3)
            return object(), [], object()

        pipeline = JNNCERAGPipeline(llm_client=mock.Mock())
        with mock.patch("rag.rag_pipeline.semantic_search.load_data", side_effect=load) as loader:
            with ThreadPoolExecutor(4) as pool:
                futures = [pool.submit(pipeline._ensure_knowledge_base) for _ in range(4)]
                self.assertTrue(entered.wait(timeout=3))
                release.set()
                for future in futures:
                    future.result()
        loader.assert_called_once()

    def test_voice_chat_rejects_oversized_transcripts_and_handles_transcriber_errors(self):
        pipeline, transcriber = mock.Mock(), mock.Mock()
        client = TestClient(create_app(lambda: pipeline, lambda: transcriber))
        files = {"audio": ("question.webm", b"test", "audio/webm")}
        transcriber.transcribe.return_value = "x" * 2001
        self.assertEqual(client.post("/api/v1/voice/chat", files=files).status_code, 422)
        transcriber.transcribe.side_effect = RuntimeError("private-input")
        response = client.post("/api/v1/voice/chat", files=files)
        self.assertEqual(response.status_code, 502)
        self.assertNotIn("private-input", response.text)
        pipeline.answer.assert_not_called()

    def test_private_speech_uses_neither_cloud_audio_endpoint(self):
        provider, transcriber = mock.Mock(), mock.Mock()
        transcriber.transcribe.return_value = "Sample question"
        answer = FakePipeline().answer("")
        answer.answer = "Contact student@example.test"
        pipeline = mock.Mock()
        pipeline.answer.return_value = answer
        client = TestClient(create_app(lambda: pipeline, lambda: transcriber, lambda: provider))
        self.assertEqual(client.post("/api/v1/voice/synthesize", json={"text": "4ZZ99CS001"}).status_code, 422)
        reply = client.post("/api/v1/voice/chat", files={"audio": ("test.wav", b"test", "audio/wav")})
        self.assertEqual(reply.status_code, 200)
        self.assertEqual(reply.json()["answer"], answer.answer)
        self.assertIsNone(reply.json()["audio_url"])
        self.assertIn("local", reply.json()["audio_error"])
        provider.synthesize.assert_not_called()

    def test_api_response_does_not_include_secret_or_prompt(self):
        response = self.client.post("/api/v1/chat", json={"question": "What is EEE intake?"})
        body = response.text.lower()
        self.assertNotIn("groq_api_key", body)
        self.assertNotIn("test-secret", body)
        self.assertNotIn("system_prompt", body)
        self.assertNotIn("retrieved_context", body)

    def test_chat_runs_rag_with_a_mocked_groq_client(self):
        groq_client = mock.Mock()
        groq_client.generate.return_value = Generation(
            text="The EEE sanctioned intake is 60.",
            elapsed_seconds=0.01,
        )
        pipeline = JNNCERAGPipeline(llm_client=groq_client)
        app = create_app(lambda: pipeline)
        retrieved = [{
            "score": 0.9,
            "semantic_score": 0.8,
            "data": {
                "id": "eee-intake",
                "title": "EEE department",
                "category": "departments",
                "source": "https://jnnce.ac.in/jnndemo/depteee.html",
                "content": "The department has sanctioned intake of 60.",
            },
        }]
        with mock.patch(
            "rag.rag_pipeline.semantic_search.load_data",
            return_value=(object(), [], object()),
        ):
            with mock.patch(
                "rag.rag_pipeline.semantic_search.search",
                return_value=retrieved,
            ):
                response = TestClient(app).post(
                    "/api/v1/chat", json={"question": "What is EEE intake?"}
                )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["answer"], "The EEE sanctioned intake is 60.")
        self.assertEqual(response.json()["source_details"][0]["title"], "EEE department")
        self.assertEqual(
            response.json()["source_details"][0]["url"],
            "https://jnnce.ac.in/jnndemo/depteee.html",
        )
        groq_client.generate.assert_called_once()

    def test_chat_accepts_bounded_conversation_history(self):
        pipeline = FakePipeline()
        client = TestClient(create_app(lambda: pipeline))
        response = client.post("/api/v1/chat", json={
            "question": "And the intake?",
            "conversation_id": "chat-1",
            "history": [{"role": "user", "content": "Tell me about EEE."}],
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(pipeline.history, [{"role": "user", "content": "Tell me about EEE."}])
        self.assertEqual(pipeline.conversation_id, "chat-1")
        self.assertRegex(pipeline.request_id, r"^[0-9a-f]{12}$")

    def test_separate_chat_requests_receive_only_their_supplied_history(self):
        pipeline = FakePipeline()
        client = TestClient(create_app(lambda: pipeline))
        for conversation_id, message in (("one", "EEE question"), ("two", "CSE question")):
            response = client.post("/api/v1/chat", json={
                "question": "What about it?",
                "conversation_id": conversation_id,
                "history": [{"role": "user", "content": message}],
            })
            self.assertEqual(response.status_code, 200)
        self.assertEqual(pipeline.histories, [
            [{"role": "user", "content": "EEE question"}],
            [{"role": "user", "content": "CSE question"}],
        ])

    def test_transcription_uses_injected_server_provider(self):
        class FakeTranscriber:
            def transcribe(self, filename, audio, content_type):
                self.arguments = (filename, audio, content_type)
                return "What is the intake of EEE?"

        transcriber = FakeTranscriber()
        pipeline = FakePipeline()
        client = TestClient(create_app(
            lambda: pipeline,
            transcription_factory=lambda: transcriber,
        ))
        response = client.post(
            "/api/v1/voice/transcribe",
            files={"audio": ("question.webm", b"fake-audio", "audio/webm")},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"text": "What is the intake of EEE?"})
        self.assertEqual(transcriber.arguments[0], "recording.webm")

    def test_transcription_rejects_unsupported_file_types_and_empty_uploads(self):
        client = TestClient(create_app(lambda: FakePipeline()))
        unsupported = client.post(
            "/api/v1/voice/transcribe",
            files={"audio": ("notes.txt", b"hello", "text/plain")},
        )
        empty = client.post(
            "/api/v1/voice/transcribe",
            files={"audio": ("question.wav", b"", "audio/wav")},
        )
        self.assertEqual(unsupported.status_code, 415)
        self.assertEqual(empty.status_code, 400)

    def test_transcription_rejects_audio_over_the_upload_limit(self):
        client = TestClient(create_app(lambda: FakePipeline()))
        response = client.post(
            "/api/v1/voice/transcribe",
            files={"audio": ("question.webm", b"x" * (MAX_AUDIO_BYTES + 1), "audio/webm")},
        )
        self.assertEqual(response.status_code, 413)

    def test_speech_prepare_preserves_native_digits_when_requested(self):
        response = self.client.post("/api/v1/voice/prepare", json={
            "text": "નમસ્કાર 21",
            "normalize_numbers": False,
        })
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), {"text": "નમસ્કાર 21"})

    def test_synthesis_returns_valid_wav_and_rejects_malformed_provider_audio(self):
        class FakeTTS:
            def __init__(self, audio):
                self.audio = audio

            def synthesize(self, text):
                return self.audio

        valid_client = TestClient(create_app(
            lambda: FakePipeline(), tts_factory=lambda: FakeTTS(sample_wav()),
        ))
        valid = valid_client.post("/api/v1/voice/synthesize", json={"text": "A short reply."})
        self.assertEqual(valid.status_code, 200)
        self.assertEqual(valid.headers["content-type"], "audio/wav")
        self.assertTrue(valid.content.startswith(b"RIFF") and valid.content[8:12] == b"WAVE")

        invalid_client = TestClient(create_app(
            lambda: FakePipeline(), tts_factory=lambda: FakeTTS(b"RIFFmalformed"),
        ))
        invalid = invalid_client.post("/api/v1/voice/synthesize", json={"text": "A short reply."})
        self.assertEqual(invalid.status_code, 502)

    def test_voice_chat_returns_transcript_text_sources_and_temporary_audio_url(self):
        class FakeTranscriber:
            def transcribe(self, filename, audio, content_type):
                return "What is the intake of EEE?"

        class FakeTTS:
            def synthesize(self, text):
                return sample_wav()

        pipeline = FakePipeline()
        client = TestClient(create_app(
            lambda: pipeline,
            transcription_factory=FakeTranscriber,
            tts_factory=FakeTTS,
        ))
        response = client.post(
            "/api/v1/voice/chat",
            files={"audio": ("question.webm", b"fake-audio", "audio/webm")},
            data={"conversation_id": "chat-voice", "history": "[]"},
        )
        self.assertEqual(response.status_code, 200)
        payload = response.json()
        self.assertEqual(payload["transcript"], "What is the intake of EEE?")
        self.assertEqual(payload["answer"], "The EEE sanctioned intake is 60.")
        self.assertTrue(payload["audio_url"].startswith("data:audio/wav;base64,"))
        self.assertIsNone(payload["audio_error"])
        self.assertEqual(pipeline.conversation_id, "chat-voice")

    def test_synthesize_returns_non_cached_wav(self):
        class FakeTTS:
            def synthesize(self, text):
                return sample_wav()

        client = TestClient(create_app(
            lambda: FakePipeline(),
            tts_factory=FakeTTS,
        ))
        response = client.post("/api/v1/voice/synthesize", json={"text": "Hello"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.headers["content-type"], "audio/wav")
        self.assertEqual(response.headers["cache-control"], "no-store")
        self.assertEqual(response.content, sample_wav())

    def test_voice_prepare_returns_speech_only_text_without_mutating_display_payload(self):
        display_text = "That's amazing 😂. Call me on 9876543210."
        response = self.client.post("/api/v1/voice/prepare", json={"text": display_text})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {"text": "That's amazing. Call me on nine eight seven six five, four three two one zero."},
        )
        self.assertIn("😂", display_text)


if __name__ == "__main__":
    unittest.main()
