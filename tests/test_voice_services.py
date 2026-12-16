import io
import unittest
import wave
from types import SimpleNamespace
from unittest.mock import Mock, patch

from rag.llm_client import GroqConfig, GroqConfigurationError
from services.speech_to_text import GroqSpeechToText, SpeechToTextError
from services.text_to_speech import (
    ARABIC_MODEL,
    ENGLISH_MODEL,
    GroqTTSProvider,
    MAX_PROVIDER_CHUNK,
    TTSProviderError,
    UnsupportedSpeechLanguage,
    configured_tts_voice,
    split_text,
    validate_wav,
)


def sample_wav(value=b"\x00\x00"):
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(8000)
        audio.writeframes(value)
    return buffer.getvalue()


class VoiceServiceTests(unittest.TestCase):
    def setUp(self):
        self.config = GroqConfig(api_key="test-secret")

    def test_transcriber_calls_groq_whisper_and_returns_text(self):
        transcriptions = Mock()
        transcriptions.create.return_value = SimpleNamespace(text="Who is Dr. H.B. Suresh, the HOD of EEE at JNNCE?")
        client = SimpleNamespace(audio=SimpleNamespace(transcriptions=transcriptions))
        service = GroqSpeechToText(client=client, config=self.config)
        text = service.transcribe("clip.webm", b"audio-bytes", "audio/webm")
        self.assertEqual(text, "Who is Dr. H.B. Suresh, the HOD of EEE at JNNCE?")
        call = transcriptions.create.call_args.kwargs
        self.assertEqual(call["model"], "whisper-large-v3-turbo")
        self.assertEqual(call["file"], ("clip.webm", b"audio-bytes", "audio/webm"))
        self.assertIn("JNNCE", call["prompt"])
        self.assertIn("Jawaharlal Nehru National College of Engineering", call["prompt"])

    def test_empty_whisper_result_is_reported_as_validation_error(self):
        transcriptions = Mock()
        transcriptions.create.return_value = SimpleNamespace(text="  ")
        service = GroqSpeechToText(
            client=SimpleNamespace(audio=SimpleNamespace(transcriptions=transcriptions)),
            config=self.config,
        )
        with self.assertRaisesRegex(SpeechToTextError, "empty transcript"):
            service.transcribe("clip.wav", b"audio-bytes", "audio/wav")

    def test_tts_splits_inputs_at_provider_limit_and_merges_wav(self):
        text = "word " * 60
        chunks = split_text(text.strip())
        self.assertTrue(all(len(chunk) <= 200 for chunk in chunks))
        speech = Mock()
        speech.create.return_value = SimpleNamespace(read=lambda: sample_wav())
        provider = GroqTTSProvider(
            client=SimpleNamespace(audio=SimpleNamespace(speech=speech)),
            config=self.config,
        )
        audio = provider.synthesize(text)
        self.assertTrue(audio.startswith(b"RIFF"))
        self.assertEqual(speech.create.call_count, len(chunks))
        self.assertTrue(all(call.kwargs["model"] == ENGLISH_MODEL for call in speech.create.call_args_list))
        self.assertTrue(all(len(call.kwargs["input"]) <= MAX_PROVIDER_CHUNK for call in speech.create.call_args_list))
        with wave.open(io.BytesIO(audio), "rb") as result:
            self.assertGreater(result.getnframes(), 0)

    def test_tts_rejects_an_empty_answer_with_a_clear_validation_error(self):
        speech = Mock()
        provider = GroqTTSProvider(
            client=SimpleNamespace(audio=SimpleNamespace(speech=speech)),
            config=self.config,
        )
        with self.assertRaisesRegex(TTSProviderError, "Enter text before requesting speech") as caught:
            provider.synthesize("  \n ")
        self.assertEqual(caught.exception.status_code, 422)
        speech.create.assert_not_called()

    def test_tts_accepts_long_answers_and_preserves_all_chunks(self):
        text = "word " * 600
        speech = Mock()
        speech.create.return_value = SimpleNamespace(content=sample_wav())
        provider = GroqTTSProvider(
            client=SimpleNamespace(audio=SimpleNamespace(speech=speech)),
            config=self.config,
        )
        audio = provider.synthesize(text)
        self.assertTrue(audio.startswith(b"RIFF") and audio[8:12] == b"WAVE")
        sent = [call.kwargs["input"] for call in speech.create.call_args_list]
        self.assertGreater(len(sent), 12)
        self.assertTrue(all(len(piece) <= MAX_PROVIDER_CHUNK for piece in sent))
        self.assertEqual(" ".join(sent).replace("  ", " ").strip(), text.strip())

    def test_tts_rejects_a_single_unbreakable_word_over_the_provider_limit(self):
        with self.assertRaisesRegex(TTSProviderError, "longer than the 200-character voice limit") as caught:
            split_text("x" * (MAX_PROVIDER_CHUNK + 1))
        self.assertEqual(caught.exception.status_code, 422)

    def test_tts_accepts_a_full_chunk_followed_by_more_text(self):
        word = "x" * MAX_PROVIDER_CHUNK
        for separator in (" ", "\n"):
            self.assertEqual(split_text(word + separator + "next"), [word, "next"])

    def test_validate_wav_returns_repaired_sizes_for_a_single_streamed_clip(self):
        original = sample_wav()
        clip = bytearray(original)
        data_size = clip.index(b"data") + 4
        clip[4:8] = clip[data_size:data_size + 4] = b"\xff" * 4
        self.assertEqual(validate_wav(bytes(clip)), original)

    def test_tts_configuration_validates_voice_for_the_chosen_model(self):
        with patch.dict("os.environ", {"GROQ_TTS_MODEL": ARABIC_MODEL}, clear=True):
            self.assertEqual(configured_tts_voice(), (ARABIC_MODEL, "fahad"))
            with patch.dict("os.environ", {"GROQ_TTS_VOICE": "hannah"}):
                with self.assertRaises(GroqConfigurationError):
                    configured_tts_voice()

    def test_tts_rejects_malformed_wav_instead_of_returning_it_to_the_browser(self):
        speech = Mock()
        speech.create.return_value = SimpleNamespace(content=b"RIFF-this-is-not-a-wav")
        provider = GroqTTSProvider(
            client=SimpleNamespace(audio=SimpleNamespace(speech=speech)),
            config=self.config,
        )
        with self.assertRaisesRegex(TTSProviderError, "malformed WAV"):
            provider.synthesize("A short response.")

    def test_english_groq_tts_does_not_claim_hindi_support(self):
        speech = Mock()
        provider = GroqTTSProvider(
            client=SimpleNamespace(audio=SimpleNamespace(speech=speech)),
            config=self.config,
        )
        with self.assertRaises(UnsupportedSpeechLanguage):
            provider.synthesize("यह हिंदी में एक वाक्य है")
        speech.create.assert_not_called()


if __name__ == "__main__":
    unittest.main()
