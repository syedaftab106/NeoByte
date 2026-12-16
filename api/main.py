"""FastAPI entry point for the JNNCE text and voice assistant."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import logging
import os
import re
import uuid
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from threading import Lock
from typing import Literal

from fastapi import Body, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, constr
from starlette.types import ASGIApp, Receive, Scope, Send

from rag.llm_client import GroqClientError, GroqConfigurationError
from rag.privacy import redact_private_text, student_names
from rag.project_records import load_project_records
from rag.rag_pipeline import JNNCERAGPipeline
from services.speech_to_text import ALLOWED_STT_MODELS, GroqSpeechToText, SpeechToTextError
from services.text_to_speech import (
    MAX_TTS_CHARACTERS,
    GroqTTSProvider,
    TTSProvider,
    TTSProviderError,
    configured_tts_voice,
    prepare_speech_text,
    validate_wav,
)

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDENT_PARENT_DATA = PROJECT_ROOT / "scraper" / "curated_student_parent.json"
EEE_BOARD_DATA = PROJECT_ROOT / "scraper" / "curated_eee_department_board.json"
MAX_AUDIO_BYTES = 15 * 1024 * 1024
MAX_QUESTION_LENGTH = 2000
MAX_JSON_BYTES = 1024 * 1024  # Includes escaped Unicode and up to 40 history turns.
ALLOWED_AUDIO_TYPES = {
    "audio/webm": ("webm", "audio/webm"),
    "audio/wav": ("wav", "audio/wav"),
    "audio/x-wav": ("wav", "audio/wav"),
    "audio/wave": ("wav", "audio/wav"),
    "audio/ogg": ("ogg", "audio/ogg"),
    "audio/mp4": ("m4a", "audio/mp4"),
    "audio/m4a": ("m4a", "audio/mp4"),
    "audio/mpeg": ("mp3", "audio/mpeg"),
    "audio/mp3": ("mp3", "audio/mpeg"),
    "audio/flac": ("flac", "audio/flac"),
}
ALLOWED_AUDIO_EXTENSIONS = {
    ".webm": ("webm", "audio/webm"),
    ".wav": ("wav", "audio/wav"),
    ".ogg": ("ogg", "audio/ogg"),
    ".m4a": ("m4a", "audio/mp4"),
    ".mp4": ("mp4", "audio/mp4"),
    ".mp3": ("mp3", "audio/mpeg"),
    ".mpeg": ("mpeg", "audio/mpeg"),
    ".flac": ("flac", "audio/flac"),
}


class RequestSizeLimit:
    """Bound streamed requests before JSON parsing or multipart file spooling."""

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send):
        if scope["type"] != "http" or scope["method"] != "POST":
            return await self.app(scope, receive, send)
        limit = MAX_JSON_BYTES
        if scope["path"] in {"/api/v1/voice/chat", "/api/v1/voice/transcribe"}:
            limit += MAX_AUDIO_BYTES  # Multipart headers and history share the JSON allowance.
        consumed = 0

        async def bounded_receive():
            nonlocal consumed
            message = await receive()
            consumed += len(message.get("body", b""))
            if consumed > limit:
                raise HTTPException(status_code=413, detail="Request body is too large.")
            return message

        await self.app(scope, bounded_receive, send)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: constr(strip_whitespace=True, min_length=1, max_length=2000)


class ChatRequest(BaseModel):
    question: constr(strip_whitespace=True, min_length=1, max_length=MAX_QUESTION_LENGTH)
    conversation_id: str | None = Field(default=None, max_length=128)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=40)


class SourceReference(BaseModel):
    url: str | None = None
    title: str
    domain: str = ""
    source_label: str | None = None
    status: str = "available"
    checked_at: str | None = None
    data_as_of: str | None = None
    category: str | None = None
    excerpt: constr(max_length=360) | None = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[str]
    source_details: list[SourceReference] = Field(default_factory=list)
    retrieved_count: int
    selected_count: int


class SynthesisRequest(BaseModel):
    text: constr(strip_whitespace=True, min_length=1, max_length=MAX_TTS_CHARACTERS)
    normalize_numbers: bool = True


class VoiceChatResponse(ChatResponse):
    transcript: str
    audio_url: str | None = None
    audio_error: str | None = None


@lru_cache(maxsize=1)
def _load_campus_records() -> tuple[dict[str, dict], list[dict]]:
    """Load the reviewed campus records once for the guided, source-linked UI."""
    with STUDENT_PARENT_DATA.open("r", encoding="utf-8") as source_file:
        student_records = json.load(source_file)
    with EEE_BOARD_DATA.open("r", encoding="utf-8") as source_file:
        eee_records = json.load(source_file)
    if not isinstance(student_records, list) or not isinstance(eee_records, list):
        raise ValueError("Curated campus records must be JSON arrays.")
    return (
        {record["id"]: record for record in student_records if isinstance(record, dict) and "id" in record},
        [record for record in eee_records if isinstance(record, dict)],
    )


def _public_campus_record(record: dict) -> dict:
    hidden_fields = {
        "id", "title", "category", "data_as_of", "source", "content",
        "provenance", "query_aliases", "authority", "source_type",
        "department_aliases", "department_name", "institution", "topic",
        "fact_type", "department",
    }
    return {
        "id": record.get("id", ""),
        "title": record.get("title", "Campus information"),
        "category": record.get("category", ""),
        "data_as_of": record.get("data_as_of"),
        "source": record.get("source", ""),
        "content": record.get("content", ""),
        "details": {key: value for key, value in record.items() if key not in hidden_fields},
    }


def _parse_be_programmes(record: dict) -> list[dict[str, object]]:
    content = str(record.get("content", ""))
    match = re.search(r"sanctioned intakes:\s*(.*?)(?:\.\s*BE duration|$)", content)
    if not match:
        return []
    programmes = []
    for item in match.group(1).split(";"):
        parts = item.strip().rsplit(" ", 1)
        if len(parts) != 2 or not parts[1].isdigit():
            continue
        programmes.append({"name": parts[0], "intake": int(parts[1])})
    return programmes


def _parse_pg_programmes(record: dict) -> list[dict[str, object]]:
    content = str(record.get("content", ""))
    return [
        {"name": name, "intake": int(intake)}
        for name, intake in re.findall(
            r"\b(MBA|MCA)\s+\([^)]*?intake\s+(\d+)", content
        )
    ]


def _campus_journey_payload() -> dict[str, object]:
    student_records, eee_records = _load_campus_records()
    project_records = load_project_records()

    def required(record_id: str) -> dict:
        record = student_records.get(record_id)
        if record is None:
            raise ValueError(f"Missing curated campus record: {record_id}")
        return record

    ug_programmes = required("student_parent_2026_ug_programmes")
    ug_eligibility = required("student_parent_2026_ug_eligibility")
    ug_fees = required("student_parent_2026_ug_fees")
    ug_documents = required("student_parent_2026_ug_documents")
    pg_programmes = required("student_parent_2026_pg_programmes")
    admissions_contacts = required("student_parent_2026_admissions_contacts")

    eee_by_id = {record.get("id"): record for record in eee_records}

    def eee_record(record_id: str) -> dict:
        record = eee_by_id.get(record_id)
        if record is None:
            raise ValueError(f"Missing curated EEE record: {record_id}")
        return record

    profile = eee_record("eee_board_2026_established")
    student_strength = eee_record("eee_board_2026_student_strength")
    faculty_strength = eee_record("eee_board_2026_faculty_strength")
    laboratories = eee_record("eee_board_2026_laboratories")
    placements = eee_record("eee_board_2026_placements")
    project_about = project_records.get("neobyte_project_about")
    placement_highlight = next(
        (record for record in project_records.values() if record.get("fact_type") == "placement"),
        None,
    )
    if project_about is None or placement_highlight is None:
        raise ValueError("Missing curated NeoByte About or placement record.")

    faculty_counts = faculty_strength.get("faculty_strength", {})
    eee_programme = next(
        (item for item in _parse_be_programmes(ug_programmes) if item.get("name") == "Electrical and Electronics Engineering (EEE)"),
        None,
    )
    if eee_programme is None:
        raise ValueError("The curated undergraduate record does not list EEE.")
    eee_programme_record = _public_campus_record(ug_programmes)
    eee_programme_record.update({
        "id": "student_parent_2026_eee_programme",
        "title": "B.E. Electrical and Electronics Engineering",
        "content": (
            "JNNCE's official 2026-27 undergraduate page lists the four-year B.E. "
            f"Electrical and Electronics Engineering programme with a sanctioned intake of {eee_programme['intake']}. "
            "The intake is a seat-sanction figure, not current enrolment. Confirm current admission availability with JNNCE."
        ),
    })
    return {
        "undergraduate": {
            "data_as_of": ug_programmes.get("data_as_of"),
            "programmes": _parse_be_programmes(ug_programmes),
            "records": {
                "programmes": _public_campus_record(ug_programmes),
                "eligibility": _public_campus_record(ug_eligibility),
                "fees": _public_campus_record(ug_fees),
                "documents": _public_campus_record(ug_documents),
                "contacts": _public_campus_record(admissions_contacts),
            },
        },
        "postgraduate": {
            "data_as_of": pg_programmes.get("data_as_of"),
            "programmes": _parse_pg_programmes(pg_programmes),
            "records": {
                "programmes": _public_campus_record(pg_programmes),
                "contacts": _public_campus_record(admissions_contacts),
            },
        },
        "eee": {
            "data_as_of": profile.get("data_as_of"),
            "source": profile.get("source", ""),
            "programme": eee_programme_record,
            "summary": {
                "year_of_establishment": profile.get("year_of_establishment"),
                "hod_person_name": profile.get("hod_person_name"),
                "sanctioned_intake": profile.get("sanctioned_intake"),
                "total_student_strength": student_strength.get("total_student_strength"),
                "faculty_count": sum(value for value in faculty_counts.values() if isinstance(value, int)),
                "laboratory_count": len(laboratories.get("laboratories", [])),
                "student_strength": student_strength.get("student_strength", {}),
                "faculty_strength": faculty_counts,
                "placements": placements.get("placements", {}),
                "placement_highlight": {
                    "student_name": placement_highlight["student_name"],
                    "batch": placement_highlight["batch"],
                    "company": placement_highlight["company"],
                    "selection": placement_highlight["selection"],
                    "internship_stipend_inr_per_month": placement_highlight["internship_stipend_inr_per_month"],
                    "ppo": placement_highlight["ppo"],
                    "source_label": placement_highlight["source_label"],
                },
            },
            "records": [_public_campus_record(record) for record in eee_records],
        },
        "about": {
            "description": project_about["description"],
            "creators": project_about["creators"],
            "guide": project_about["guide"],
            "department": project_about["department_display"],
            "batch": project_about["batch"],
        },
    }


def _history_payload(history: list[HistoryMessage]) -> list[dict[str, str]]:
    try:
        limit = int(os.getenv("CHAT_HISTORY_LIMIT", "20"))
    except ValueError:
        limit = 20
    limit = max(0, min(20, limit))
    return [item.model_dump() for item in history[-limit:]] if limit else []


def _audio_metadata(upload: UploadFile) -> tuple[str, str]:
    if not upload.filename:
        raise HTTPException(status_code=400, detail="Choose an audio recording first.")
    media_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
    if media_type in ALLOWED_AUDIO_TYPES:
        extension, canonical_type = ALLOWED_AUDIO_TYPES[media_type]
        filename_extension = Path(upload.filename).suffix.lower()
        if filename_extension in ALLOWED_AUDIO_EXTENSIONS:
            extension, canonical_type = ALLOWED_AUDIO_EXTENSIONS[filename_extension]
        return f"recording.{extension}", canonical_type
    suffix = Path(upload.filename).suffix.lower()
    if suffix in ALLOWED_AUDIO_EXTENSIONS:
        extension, canonical_type = ALLOWED_AUDIO_EXTENSIONS[suffix]
        return f"recording.{extension}", canonical_type
    raise HTTPException(status_code=415, detail="Use a supported audio recording (WebM, WAV, OGG, MP4, MP3, or FLAC).")


async def _read_audio(upload: UploadFile) -> tuple[str, str, bytes]:
    filename, media_type = _audio_metadata(upload)
    try:
        content = await upload.read(MAX_AUDIO_BYTES + 1)
    finally:
        await upload.close()
    if not content:
        raise HTTPException(status_code=400, detail="The audio recording is empty.")
    if len(content) > MAX_AUDIO_BYTES:
        raise HTTPException(status_code=413, detail="Audio files must be 15 MB or smaller.")
    return filename, media_type, content


def _parse_form_history(raw: str) -> list[HistoryMessage]:
    if len(raw) > 48_000:
        raise HTTPException(status_code=413, detail="Conversation context is too large.")
    try:
        value = json.loads(raw or "[]")
        if not isinstance(value, list):
            raise ValueError("history must be a list")
        return [HistoryMessage.model_validate(item) for item in value[-40:]]
    except (RecursionError, TypeError, ValueError) as error:
        raise HTTPException(status_code=422, detail="Conversation history is malformed.") from error


def _answer(
    app: FastAPI,
    question: str,
    history: list[HistoryMessage],
    conversation_id: str | None = None,
):
    request_id = uuid.uuid4().hex[:12]
    try:
        with app.state.pipeline_lock:
            if app.state.pipeline is None:
                app.state.pipeline = app.state.pipeline_factory()
        history_payload = _history_payload(history)
        conversation_tag = (
            hashlib.sha256(conversation_id.encode("utf-8")).hexdigest()[:12]
            if conversation_id
            else "untracked"
        )
        logger.debug(
            "Chat request request_id=%s conversation_id=%s history_messages=%d question_chars=%d",
            request_id,
            conversation_tag,
            len(history_payload),
            len(question),
        )
        result = app.state.pipeline.answer(
            question,
            history=history_payload,
            conversation_id=conversation_id,
            request_id=request_id,
        )
    except GroqConfigurationError:
        logger.error("Chat configuration is incomplete.")
        raise HTTPException(status_code=503, detail="The assistant is not configured.") from None
    except GroqClientError as error:
        logger.error("Groq request could not be completed (%s).", type(error).__name__)
        raise HTTPException(status_code=502, detail=str(error)) from None
    except FileNotFoundError:
        logger.error("RAG knowledge-base artifacts are missing.")
        raise HTTPException(status_code=503, detail="The JNNCE knowledge base is unavailable.") from None
    except (RuntimeError, ValueError) as error:
        logger.error("Chat request failed (%s).", type(error).__name__)
        raise HTTPException(status_code=503, detail="The assistant could not process this question.") from None
    except Exception as error:
        logger.error("Unexpected chat service failure (%s).", type(error).__name__)
        raise HTTPException(status_code=503, detail="The assistant is temporarily unavailable.") from None
    return ChatResponse(
        answer=result.answer,
        sources=result.sources,
        source_details=getattr(result, "source_details", []),
        retrieved_count=len(result.retrieved_chunks),
        selected_count=len(result.selected_chunks),
    )


def create_app(
    pipeline_factory: Callable[[], JNNCERAGPipeline] | None = None,
    transcription_factory: Callable[[], GroqSpeechToText] | None = None,
    tts_factory: Callable[[], TTSProvider] | None = None,
) -> FastAPI:
    app = FastAPI(
        title="JNNCE Institutional Assistant API",
        version="1.1.0",
        description="Grounded JNNCE answers with server-side Groq speech services.",
    )
    app.add_middleware(RequestSizeLimit)
    # Framework validation errors can contain the entire rejected input.
    @app.exception_handler(RequestValidationError)
    async def invalid_input(request: Request, error: RequestValidationError):
        return JSONResponse(status_code=422, content={"detail": "Invalid or missing request fields."})

    allowed_origins = [
        origin.strip().rstrip("/")
        for origin in os.getenv("CORS_ALLOWED_ORIGINS", "").split(",")
        if origin.strip()
    ]
    if "*" in allowed_origins:
        raise ValueError("CORS_ALLOWED_ORIGINS must list exact dashboard origins.")
    if allowed_origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=allowed_origins,
            allow_methods=["GET", "POST", "OPTIONS"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def add_security_headers(request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault(
            "Permissions-Policy", "camera=(self), microphone=(self), geolocation=()"
        )
        if request.url.path.startswith("/api/v1/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    app.state.pipeline = None
    app.state.pipeline_lock = Lock()
    app.state.pipeline_factory = pipeline_factory or JNNCERAGPipeline
    app.state.transcriber = None
    app.state.transcription_factory = transcription_factory or GroqSpeechToText
    app.state.tts_provider = None
    app.state.tts_factory = tts_factory or GroqTTSProvider

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/api/v1/campus/journeys")
    def campus_journeys() -> dict[str, object]:
        """Return only reviewed records needed by admissions and EEE guide views."""
        try:
            return _campus_journey_payload()
        except (OSError, KeyError, TypeError, ValueError) as error:
            logger.error("Campus guide data is unavailable (%s).", type(error).__name__)
            raise HTTPException(
                status_code=503,
                detail="The campus guide data is temporarily unavailable.",
            ) from None

    @app.get("/api/v1/config")
    def public_config() -> dict[str, object]:
        configured = bool(os.getenv("GROQ_API_KEY", "").strip())
        stt_model = os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo").strip()
        speech_configured = configured
        try:
            configured_tts_voice()
        except GroqConfigurationError:
            speech_configured = False
        try:
            history_limit = max(0, min(20, int(os.getenv("CHAT_HISTORY_LIMIT", "20"))))
        except ValueError:
            history_limit = 20
        return {
            "server_transcription_configured": configured and stt_model in ALLOWED_STT_MODELS,
            "server_speech_configured": speech_configured,
            "browser_speech_detection_enabled": True,
            "max_audio_bytes": MAX_AUDIO_BYTES,
            "history_message_limit": history_limit,
        }

    @app.post("/api/v1/chat", response_model=ChatResponse)
    def chat(request: ChatRequest) -> ChatResponse:
        return _answer(app, request.question, request.history, request.conversation_id)

    async def recognize(audio: UploadFile) -> str:
        filename, media_type, content = await _read_audio(audio)
        try:
            if app.state.transcriber is None:
                app.state.transcriber = app.state.transcription_factory()
            text = await asyncio.to_thread(
                app.state.transcriber.transcribe, filename, content, media_type
            )
        except GroqConfigurationError:
            raise HTTPException(status_code=503, detail="Speech recognition is not configured.") from None
        except SpeechToTextError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from None
        except Exception as error:
            logger.error("Unexpected transcription failure (%s).", type(error).__name__)
            raise HTTPException(status_code=502, detail="Speech recognition is temporarily unavailable.") from None
        if not isinstance(text, str) or not text.strip():
            raise HTTPException(status_code=422, detail="Speech recognition returned an empty transcript.")
        return text.strip()

    @app.post("/api/v1/voice/transcribe")
    async def transcribe(audio: UploadFile = File(...)) -> dict[str, str]:
        return {"text": await recognize(audio)}

    async def speech_audio(text: str) -> bytes:
        if redact_private_text(text) != text or student_names().search(text):
            raise TTSProviderError("Use a local device voice for this reply.", 422)
        if app.state.tts_provider is None:
            app.state.tts_provider = app.state.tts_factory()
        audio = await asyncio.to_thread(app.state.tts_provider.synthesize, text)
        return validate_wav(audio)

    @app.post("/api/v1/voice/synthesize")
    async def synthesize(payload: SynthesisRequest = Body(...)):
        try:
            audio_bytes = await speech_audio(payload.text)
        except GroqConfigurationError:
            raise HTTPException(status_code=503, detail="Speech synthesis is not configured.") from None
        except TTSProviderError as error:
            raise HTTPException(status_code=error.status_code, detail=str(error)) from None
        except Exception as error:
            logger.error("Unexpected speech synthesis failure (%s).", type(error).__name__)
            raise HTTPException(status_code=502, detail="Speech synthesis is temporarily unavailable.") from None
        return StreamingResponse(
            iter([audio_bytes]),
            media_type="audio/wav",
            headers={"Cache-Control": "no-store", "Content-Disposition": "inline; filename=answer.wav"},
        )

    @app.post("/api/v1/voice/prepare")
    def prepare_voice_text(payload: SynthesisRequest = Body(...)):
        """Return speech-only phrasing for the browser voice fallback."""
        return {"text": prepare_speech_text(payload.text, normalize_numbers=payload.normalize_numbers)}

    @app.post("/api/v1/voice/chat", response_model=VoiceChatResponse)
    async def voice_chat(
        audio: UploadFile = File(...),
        conversation_id: str | None = Form(default=None, max_length=128),
        history: str = Form(default="[]"),
    ) -> VoiceChatResponse:
        history_items = _parse_form_history(history)
        transcript = await recognize(audio)
        if len(transcript) > MAX_QUESTION_LENGTH:
            raise HTTPException(status_code=422, detail="Please record a shorter question.")
        answer = await asyncio.to_thread(
            _answer, app, transcript, history_items, conversation_id
        )
        audio_url = None
        audio_error = None
        try:
            spoken = await speech_audio(answer.answer)
            audio_url = "data:audio/wav;base64," + base64.b64encode(spoken).decode("ascii")
        except GroqConfigurationError:
            audio_error = "Speech synthesis is not configured."
        except TTSProviderError as error:
            audio_error = str(error)
            logger.info("Voice reply audio unavailable (%s).", type(error).__name__)
        except Exception as error:
            audio_error = "Server speech is unavailable; use browser speech if available."
            logger.warning("Unexpected voice reply synthesis failure (%s).", type(error).__name__)
        return VoiceChatResponse(
            transcript=transcript,
            answer=answer.answer,
            sources=answer.sources,
            source_details=getattr(answer, "source_details", []),
            retrieved_count=answer.retrieved_count,
            selected_count=answer.selected_count,
            audio_url=audio_url,
            audio_error=audio_error,
        )

    frontend = Path(__file__).resolve().parents[1] / "frontend" / "dist"
    if (frontend / "index.html").exists():
        app.mount("/", StaticFiles(directory=frontend, html=True), name="dashboard")
    return app


app = create_app()
