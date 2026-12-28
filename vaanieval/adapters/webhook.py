"""Custom HTTP voice-agent webhook adapter (POST multipart audio -> JSON {text})."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

import httpx

from vaanieval.adapters.base import ASRAdapter
from vaanieval.adapters.sarvam import mime_for_audio
from vaanieval.schemas import TranscriptionResult


class WebhookAdapter(ASRAdapter):
    provider = "webhook"

    def __init__(self, endpoint_url: str, model_label: str = "custom-endpoint", timeout_s: float = 30.0) -> None:
        self.endpoint_url = endpoint_url
        self.model = model_label
        self.timeout_s = timeout_s

    def transcribe(
        self,
        audio_path: str | Path,
        language_code: str = "hi-IN",
        keyterms: Optional[list[str]] = None,
        mode: str = "transcribe",
    ) -> TranscriptionResult:
        p = Path(audio_path)
        if not p.exists():
            return TranscriptionResult(provider=self.provider, model=self.model, error_type="FileNotFound", error_message=str(p), http_status=None)
        t0 = time.perf_counter()
        try:
            with open(p, "rb") as f, httpx.Client(timeout=self.timeout_s) as client:
                resp = client.post(
                    self.endpoint_url,
                    data={"language_code": language_code, "mode": mode, "keyterms": ",".join(keyterms or [])},
                    files={"file": (p.name, f, mime_for_audio(p))},
                )
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                return TranscriptionResult(provider=self.provider, model=self.model, latency_ms=round(ms, 1), http_status=resp.status_code, error_type=f"HTTP_{resp.status_code}", error_message=resp.text[:200])
            data = resp.json()
            return TranscriptionResult(provider=self.provider, model=self.model, text=str(data.get("text") or data.get("transcript") or "").strip(), latency_ms=round(ms, 1), http_status=200)
        except Exception as exc:
            return TranscriptionResult(provider=self.provider, model=self.model, http_status=None, error_type=type(exc).__name__, error_message=str(exc)[:200])
