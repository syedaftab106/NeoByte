"""Provider-neutral speech synthesis with Groq Orpheus WAV output."""

from __future__ import annotations

import logging
import os
import re
import unicodedata
import wave
from io import BytesIO
from typing import Any, Protocol

from rag.llm_client import GroqConfig, GroqConfigurationError
from services.speech_normalization import prepare_speech_text

logger = logging.getLogger(__name__)
ENGLISH_MODEL = "canopylabs/orpheus-v1-english"
ARABIC_MODEL = "canopylabs/orpheus-arabic-saudi"
MODEL_VOICES = {
    ENGLISH_MODEL: {"autumn", "diana", "hannah", "austin", "daniel", "troy"},
    ARABIC_MODEL: {"abdullah", "fahad", "sultan", "lulwa", "noura", "aisha"},
}
MAX_TTS_CHARACTERS = 12000
MAX_PROVIDER_CHUNK = 200
UNKNOWN_WAV_SIZE = 0xFFFFFFFF


class TTSProviderError(RuntimeError):
    """Safe-to-display synthesis error."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


class UnsupportedSpeechLanguage(TTSProviderError):
    def __init__(self, message: str):
        super().__init__(message, 422)


class TTSProvider(Protocol):
    def synthesize(self, text: str) -> bytes: ...


def configured_tts_voice() -> tuple[str, str]:
    """Validate the model and voice without creating a provider client."""
    model = os.getenv("GROQ_TTS_MODEL", ENGLISH_MODEL).strip()
    if model not in MODEL_VOICES:
        raise GroqConfigurationError(
            "GROQ_TTS_MODEL must be an Orpheus English or Arabic Saudi model."
        )
    default_voice = "hannah" if model == ENGLISH_MODEL else "fahad"
    voice = os.getenv("GROQ_TTS_VOICE", default_voice).strip().lower()
    if voice not in MODEL_VOICES[model]:
        raise GroqConfigurationError("GROQ_TTS_VOICE is not supported by the selected TTS model.")
    return model, voice


def split_text(text: str, limit: int = MAX_PROVIDER_CHUNK) -> list[str]:
    """Split near sentence or phrase boundaries into endpoint-compatible pieces."""
    return [piece for piece, _pause in _split_text_segments(text, limit)]


def _split_text_segments(text: str, limit: int) -> list[tuple[str, float]]:
    text = re.sub(r"[ \t]+", " ", text.strip())
    text = re.sub(r"\n{3,}", "\n\n", text)
    if limit < 1:
        raise ValueError("Chunk limit must be positive.")
    chunks: list[str] = []
    pauses: list[float] = []
    while len(text) > limit:
        window = text[:limit]
        candidates = [
            (window.rfind("\n\n"), 2, 0.46), (window.rfind("\n"), 1, 0.36),
            (window.rfind(". "), 1, 0.32), (window.rfind("? "), 1, 0.34),
            (window.rfind("! "), 1, 0.32), (window.rfind("; "), 1, 0.25),
            (window.rfind(": "), 1, 0.23), (window.rfind(", "), 1, 0.17),
        ]
        boundary, width, pause = max(candidates, key=lambda item: item[0])
        if boundary < limit // 2:
            # Whitespace just beyond the limit still ends a valid full chunk.
            boundary = max(text.rfind(" ", 0, limit + 1), text.rfind("\n", 0, limit + 1))
            width, pause = 1, 0.36 if text[boundary] == "\n" else 0.12
        if boundary <= 0:
            raise TTSProviderError(
                f"Speech text contains a word or identifier longer than the {limit}-character voice limit.",
                422,
            )
        else:
            end = boundary + width
            if width == 1 and text[boundary] in ".?!;:,":
                pause = {".": 0.32, "?": 0.34, "!": 0.32, ";": 0.25, ":": 0.23, ",": 0.17}[text[boundary]]
        piece = text[:end].strip()
        if not piece:
            end = limit
            piece, pause = text[:end].strip(), 0.12
        chunks.append(piece)
        pauses.append(pause)
        text = text[end:].strip()
    if text:
        chunks.append(text)
    return list(zip(chunks, pauses + [0.0]))


def _language_matches(text: str, model: str) -> bool:
    scripts = set()
    for character in text:
        if not character.isalpha():
            continue
        name = unicodedata.name(character, "")
        scripts.add("ARABIC" if "ARABIC" in name else "LATIN" if "LATIN" in name else "OTHER")
    if model == ENGLISH_MODEL:
        return not scripts or scripts <= {"LATIN"}
    return not scripts or scripts <= {"ARABIC"}


def _repair_streaming_wav_sizes(audio: bytes) -> bytes:
    """Replace streaming WAV size sentinels with the received byte counts."""
    if len(audio) < 12 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        return audio

    repaired = bytearray(audio)
    if int.from_bytes(repaired[4:8], "little") == UNKNOWN_WAV_SIZE:
        repaired[4:8] = (len(repaired) - 8).to_bytes(4, "little")

    offset = 12
    while offset + 8 <= len(repaired):
        chunk_id = repaired[offset:offset + 4]
        chunk_size = int.from_bytes(repaired[offset + 4:offset + 8], "little")
        data_start = offset + 8
        if chunk_id == b"data":
            if chunk_size == UNKNOWN_WAV_SIZE:
                actual_size = len(repaired) - data_start
                if actual_size > UNKNOWN_WAV_SIZE:
                    raise TTSProviderError("Speech audio is too large to process safely.")
                repaired[offset + 4:offset + 8] = actual_size.to_bytes(4, "little")
            break
        if chunk_size == UNKNOWN_WAV_SIZE:
            break
        next_chunk = data_start + chunk_size + (chunk_size & 1)
        if next_chunk > len(repaired):
            break
        offset = next_chunk
    return bytes(repaired)


def _merge_wav(parts: list[bytes], pauses: list[float] | None = None) -> bytes:
    if not parts:
        raise TTSProviderError("Speech synthesis returned no audio.")
    readers = []
    try:
        parts = [_repair_streaming_wav_sizes(part) for part in parts]
        for part in parts:
            if len(part) < 12 or part[:4] != b"RIFF" or part[8:12] != b"WAVE":
                raise TTSProviderError("Speech synthesis returned malformed WAV audio.")
            readers.append(wave.open(BytesIO(part), "rb"))
        params = readers[0].getparams()
        if params.nframes <= 0 or params.comptype != "NONE":
            raise TTSProviderError("Speech synthesis returned empty or unsupported WAV audio.")
        signature = (params.nchannels, params.sampwidth, params.framerate, params.comptype, params.compname)
        if any(
            p.nframes <= 0 or
            (p.nchannels, p.sampwidth, p.framerate, p.comptype, p.compname) != signature
            for p in (reader.getparams() for reader in readers[1:])
        ):
            raise TTSProviderError("Speech audio segments use incompatible formats.")
        frames = []
        for reader in readers:
            current_params = reader.getparams()
            data = reader.readframes(current_params.nframes)
            expected_bytes = current_params.nframes * current_params.nchannels * current_params.sampwidth
            if len(data) != expected_bytes:
                raise TTSProviderError("Speech synthesis returned truncated WAV audio.")
            frames.append(data)
        if len(parts) == 1:
            return parts[0]
        output = BytesIO()
        with wave.open(output, "wb") as writer:
            writer.setnchannels(params.nchannels)
            writer.setsampwidth(params.sampwidth)
            writer.setframerate(params.framerate)
            writer.setcomptype(params.comptype, params.compname)
            for index, audio_frames in enumerate(frames):
                if index:
                    pause = pauses[index - 1] if pauses and index - 1 < len(pauses) else 0.18
                    silence_frames = int(params.framerate * pause)
                    writer.writeframes(b"\x00" * silence_frames * params.nchannels * params.sampwidth)
                writer.writeframes(audio_frames)
        return output.getvalue()
    except TTSProviderError:
        raise
    except (wave.Error, EOFError, OSError) as error:
        raise TTSProviderError("Speech synthesis returned malformed WAV audio.") from error
    finally:
        for reader in readers:
            reader.close()


def validate_wav(audio: bytes) -> bytes:
    """Validate a provider result before any API route labels it as audio/wav."""
    return _merge_wav([audio])


class GroqTTSProvider:
    """Groq TTS wrapper; it only speaks languages supported by its model."""

    def __init__(self, client: Any | None = None, config: GroqConfig | None = None):
        self.config = config or GroqConfig.from_env()
        self.model, self.voice = configured_tts_voice()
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

    def synthesize(self, text: str) -> bytes:
        text = text.strip()
        if not text:
            raise TTSProviderError("Enter text before requesting speech.", 422)
        if len(text) > MAX_TTS_CHARACTERS:
            raise TTSProviderError(
                f"Text is too long to read aloud (limit: {MAX_TTS_CHARACTERS} characters).", 422
            )
        if not _language_matches(text, self.model):
            language = "English" if self.model == ENGLISH_MODEL else "Saudi Arabic"
            raise UnsupportedSpeechLanguage(
                f"Groq speech currently supports {language} with the configured model. "
                "Use a matching browser voice for this response."
            )

        # Every provider receives speech-only content. The English model gets
        # contextual number/acronym normalization; the Arabic model keeps its
        # native words and numerals while still stripping UI markup and emoji.
        speech_text = prepare_speech_text(text, normalize_numbers=self.model == ENGLISH_MODEL)
        if not speech_text.strip():
            raise TTSProviderError("There is no speakable text in this message.", 422)
        if len(speech_text) > MAX_TTS_CHARACTERS * 4:
            raise TTSProviderError("Text expands too much to read aloud safely.", 422)

        audio_parts: list[bytes] = []
        segments = _split_text_segments(speech_text, MAX_PROVIDER_CHUNK)
        for piece, _pause in segments:
            try:
                response = self.client.audio.speech.create(
                    model=self.model,
                    voice=self.voice,
                    input=piece,
                    response_format="wav",
                    timeout=self.config.timeout_seconds,
                )
                if hasattr(response, "read"):
                    audio = response.read()
                elif hasattr(response, "content"):
                    audio = response.content
                else:
                    raise TTSProviderError("Speech synthesis returned a malformed response.")
                if not isinstance(audio, bytes) or not audio:
                    raise TTSProviderError("Speech synthesis returned empty audio.")
                audio_parts.append(audio)
            except TTSProviderError:
                raise
            except Exception as error:
                status = getattr(error, "status_code", None)
                try:
                    status = int(status) if status is not None else None
                except (TypeError, ValueError):
                    status = None
                body = getattr(error, "body", None)
                provider_detail = body.get("error") if isinstance(body, dict) else None
                provider_code = (
                    provider_detail.get("code")
                    if isinstance(provider_detail, dict)
                    and isinstance(provider_detail.get("code"), str)
                    else None
                )
                logger.warning(
                    "Groq speech synthesis failed (status=%s, code=%s).",
                    status or "network",
                    "model_terms_required" if provider_code == "model_terms_required" else "provider_error",
                )
                if status == 429:
                    raise TTSProviderError("Speech synthesis is rate limited. Please retry shortly.", 429) from None
                if status in {401, 403}:
                    raise TTSProviderError("Speech synthesis credentials or model access are unavailable.", 503) from None
                if provider_code == "model_terms_required":
                    raise TTSProviderError(
                        "Groq requires accepting the Orpheus speech model terms for this account. "
                        "Accept them in the Groq Console, or use browser speech fallback.",
                        503,
                    ) from None
                if status == 400:
                    raise TTSProviderError(
                        "Groq rejected the speech request. Check the selected model, voice, and text length.",
                        502,
                    ) from None
                if status is not None and status >= 500:
                    raise TTSProviderError("Speech synthesis is temporarily unavailable.", 502) from None
                raise TTSProviderError("Could not reach speech synthesis. Check the backend network and retry.", 502) from None
        return _merge_wav(audio_parts, [pause for _piece, pause in segments[:-1]])
