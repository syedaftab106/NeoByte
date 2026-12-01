"""Small standard-library client for a remotely hosted JNNCE backend."""

from __future__ import annotations

import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


class BackendClientError(RuntimeError):
    """Safe-to-display client-side backend error."""


class BackendClient:
    def __init__(self, base_url: str | None = None, timeout_seconds: float = 60):
        self.base_url = (base_url or os.getenv("BACKEND_URL", "")).strip().rstrip("/")
        if not self.base_url:
            raise BackendClientError("Set BACKEND_URL to the deployed assistant backend.")
        self.timeout_seconds = timeout_seconds

    def chat(self, question: str) -> dict:
        payload = json.dumps({"question": question}).encode("utf-8")
        request = Request(
            f"{self.base_url}/api/v1/chat",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urlopen(request, timeout=self.timeout_seconds) as response:
                try:
                    data = json.loads(response.read().decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError):
                    raise BackendClientError("Backend returned invalid JSON.") from None
        except HTTPError as error:
            try:
                detail = json.loads(error.read().decode("utf-8")).get("detail", "")
            except (ValueError, AttributeError):
                detail = ""
            raise BackendClientError(detail or f"Backend returned HTTP {error.code}.") from None
        except (URLError, TimeoutError, OSError):
            raise BackendClientError("Could not reach BACKEND_URL. Check the server and network.") from None
        if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
            raise BackendClientError("Backend returned an invalid response.")
        return data
