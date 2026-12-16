"""Groq Whisper adapter for server-side speech transcription."""

from __future__ import annotations

import logging
import os
from typing import Any

from rag.llm_client import GroqConfig, GroqConfigurationError

logger = logging.getLogger(__name__)
DEFAULT_STT_MODEL = "whisper-large-v3-turbo"
ALLOWED_STT_MODELS = {"whisper-large-v3-turbo", "whisper-large-v3"}
INSTITUTIONAL_TRANSCRIPTION_PROMPT = (
    "JNNCE, Jawaharlal Nehru National College of Engineering, Shivamogga, Karnataka. "
    "Campus terms include CET, COMEDK, B.E., EEE, ECE, CSE, ISE, AIML, RAI, VTU, and HOD."
)


class SpeechToTextError(RuntimeError):
    """Provider failure with a safe display message and HTTP status."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class GroqSpeechToText:
    def __init__(
        self,
        client: Any | None = None,
        model: str | None = None,
        config: GroqConfig | None = None,
    ):
        self.config = config or GroqConfig.from_env()
        self.model = model or os.getenv("GROQ_STT_MODEL", DEFAULT_STT_MODEL).strip()
        if self.model not in ALLOWED_STT_MODELS:
            raise GroqConfigurationError(
                "GROQ_STT_MODEL must be whisper-large-v3-turbo or whisper-large-v3."
            )
        if client is None:
            try:
                from groq import Groq
            except ImportError as error:
                raise GroqConfigurationError(
                    "The Groq SDK is not installed. Install project requirements."
                ) from error
            client = Groq(
                api_key=self.config.api_key,
                timeout=self.config.timeout_seconds,
                max_retries=0,
            )
        self.client = client

    def transcribe(self, filename: str, audio: bytes, content_type: str) -> str:
        if not audio:
            raise SpeechToTextError("The audio recording is empty.", 400)
        try:
            response = self.client.audio.transcriptions.create(
                file=(filename, audio, content_type),
                model=self.model,
                prompt=INSTITUTIONAL_TRANSCRIPTION_PROMPT,
                response_format="json",
                temperature=0.0,
                timeout=self.config.timeout_seconds,
            )
            text = getattr(response, "text", None)
            if not isinstance(text, str) or not text.strip():
                raise SpeechToTextError(
                    "Speech recognition returned an empty transcript. Try recording again.",
                    422,
                )

            return text.strip()
        except SpeechToTextError:
            raise
        except Exception as error:
            status = getattr(error, "status_code", None)
            try:
                status = int(status) if status is not None else None
            except (TypeError, ValueError):
                status = None
            logger.warning("Groq transcription failed (status=%s).", status or "network")
            if status == 429:
                raise SpeechToTextError("Speech recognition is rate limited. Please retry shortly.", 429) from None
            if status in {400, 413, 415, 422}:
                raise SpeechToTextError("Groq could not process this audio format or recording.", 422) from None
            if status in {401, 403}:
                raise SpeechToTextError("Speech recognition credentials or model access are unavailable.", 503) from None
            if status is not None and status >= 500:
                raise SpeechToTextError("Speech recognition is temporarily unavailable.", 502) from None
            raise SpeechToTextError("Could not reach speech recognition. Check the backend network and retry.", 502) from None
