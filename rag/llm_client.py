"""Groq cloud client for grounded JNNCE answers."""

from __future__ import annotations

import logging
import os
import random
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from rag.privacy import mask_student_names, redact_private_text

logger = logging.getLogger(__name__)
DEFAULT_MODEL = "openai/gpt-oss-20b"


class GroqConfigurationError(RuntimeError):
    """Raised when required Groq configuration is missing or invalid."""


class GroqClientError(RuntimeError):
    """Safe-to-display Groq generation error without provider secrets."""


@dataclass(frozen=True)
class Generation:
    text: str
    elapsed_seconds: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None


@dataclass(frozen=True)
class GroqConfig:
    api_key: str = field(repr=False)
    model: str = DEFAULT_MODEL
    temperature: float = 0.1
    max_tokens: int = 300
    timeout_seconds: float = 30.0
    max_retries: int = 2

    @classmethod
    def from_env(cls) -> "GroqConfig":
        key = os.getenv("GROQ_API_KEY", "").strip()
        if not key:
            raise GroqConfigurationError(
                "GROQ_API_KEY is required. Set it in the backend environment."
            )
        try:
            temperature = float(os.getenv("GROQ_TEMPERATURE", "0.1"))
            max_tokens = int(os.getenv("GROQ_MAX_TOKENS", "300"))
            timeout = float(os.getenv("GROQ_TIMEOUT", "30"))
            retries = int(os.getenv("GROQ_MAX_RETRIES", "2"))
        except ValueError as error:
            raise GroqConfigurationError(
                "GROQ_TEMPERATURE, GROQ_MAX_TOKENS, GROQ_TIMEOUT, and "
                "GROQ_MAX_RETRIES must be numeric values."
            ) from error
        if not 0 <= temperature <= 2:
            raise GroqConfigurationError("GROQ_TEMPERATURE must be between 0 and 2.")
        if max_tokens <= 0 or timeout <= 0 or retries < 0:
            raise GroqConfigurationError(
                "GROQ_MAX_TOKENS and GROQ_TIMEOUT must be positive; "
                "GROQ_MAX_RETRIES cannot be negative."
            )
        return cls(
            api_key=key,
            model=os.getenv("GROQ_MODEL", DEFAULT_MODEL).strip() or DEFAULT_MODEL,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout_seconds=timeout,
            max_retries=retries,
        )


class GroqLLMClient:
    """Groq chat-completions adapter with bounded transient retries."""

    def __init__(self, config: GroqConfig | None = None, client: Any | None = None):
        self.config = config or GroqConfig.from_env()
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

    @staticmethod
    def _status_code(error: Exception) -> int | None:
        try:
            status = getattr(error, "status_code", None)
            return int(status) if status is not None else None
        except (TypeError, ValueError):
            return None

    @staticmethod
    def _retry_after(error: Exception) -> float | None:
        headers = getattr(getattr(error, "response", None), "headers", {}) or {}
        try:
            return max(0.0, min(5.0, float(headers.get("retry-after"))))
        except (TypeError, ValueError):
            return None

    @classmethod
    def _is_transient(cls, error: Exception) -> bool:
        status = cls._status_code(error)
        if status is not None:
            return status == 429 or 500 <= status <= 599
        return error.__class__.__name__ in {
            "APIConnectionError", "APITimeoutError", "TimeoutError", "ConnectionError"
        }

    def generate(
        self,
        messages: Sequence[dict[str, str]],
        *,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Generation:
        started = time.perf_counter()
        outbound, names = mask_student_names(messages)
        attempts = self.config.max_retries + 1
        for attempt in range(attempts):
            try:
                request_options: dict[str, Any] = {
                    "model": self.config.model,
                    "messages": outbound,
                    "temperature": self.config.temperature if temperature is None else temperature,
                    "max_completion_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
                    "timeout": self.config.timeout_seconds,
                }
                if self.config.model in {"openai/gpt-oss-20b", "openai/gpt-oss-120b"}:
                    request_options["reasoning_effort"] = "low"
                response = self.client.chat.completions.create(**request_options)
                try:
                    text = response.choices[0].message.content
                except (AttributeError, IndexError, KeyError, TypeError):
                    raise GroqClientError("Groq returned a malformed response.") from None
                if not isinstance(text, str) or not text.strip():
                    raise GroqClientError("Groq returned an empty or malformed answer.")
                for label, name in names.items():
                    text = text.replace(label, name)
                usage = getattr(response, "usage", None)
                return Generation(
                    text=redact_private_text(text.strip(), allow_contacts=True),
                    elapsed_seconds=time.perf_counter() - started,
                    prompt_tokens=getattr(usage, "prompt_tokens", None),
                    completion_tokens=getattr(usage, "completion_tokens", None),
                )
            except GroqClientError:
                raise
            except Exception as error:
                status = self._status_code(error)
                if self._is_transient(error) and attempt < attempts - 1:
                    delay = self._retry_after(error)
                    if delay is None:
                        delay = min(4.0, 0.5 * (2 ** attempt)) + random.uniform(0, 0.1)
                    logger.warning(
                        "Transient Groq failure (status=%s); retry %s/%s.",
                        status or "network", attempt + 1, self.config.max_retries,
                    )
                    time.sleep(delay)
                    continue
                logger.error("Groq generation failed (status=%s).", status or "network")
                if status in (401, 403):
                    raise GroqClientError(
                        "Groq rejected the API credentials or access to this model."
                    ) from None
                if status == 404:
                    raise GroqClientError("The configured Groq model is unavailable.") from None
                if status == 429:
                    raise GroqClientError("Groq rate limit reached. Please retry shortly.") from None
                if status is not None and status >= 500:
                    raise GroqClientError(
                        "Groq is temporarily unavailable. Please retry shortly."
                    ) from None
                if status is not None:
                    raise GroqClientError("Groq rejected the generation request.") from None
                raise GroqClientError(
                    "Could not reach Groq. Check the backend network and retry."
                ) from None
        raise GroqClientError("Groq generation failed after bounded retries.")
