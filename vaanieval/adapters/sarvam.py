"""Sarvam AI REST client (httpx) covering saaras:v4, bulbul:v4-flash, mayura:v1, sarvam-105b.

Features:
- Content-addressed SHA-256 SQLite caching (reruns cost 0 credits)
- Exponential backoff with jitter on HTTP 429 / 5xx
- Hard typed stop on HTTP 402 (insufficient quota) — NEVER silent empty strings
- Reads SARVAM_API_KEY strictly from environment / local .env (never logs key)
"""

from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any, Optional

import httpx

from vaanieval.adapters.base import ASRAdapter
from vaanieval.cache import APICache, EST_CREDITS_PER_1K_CHARS, EST_CREDITS_PER_MIN_STT, file_sha256, make_cache_key
from vaanieval.schemas import TranscriptionResult

SARVAM_BASE_URL = "https://api.sarvam.ai"

AUDIO_MIME_TYPES: dict[str, str] = {
    ".wav": "audio/wav",
    ".mp3": "audio/mpeg",
    ".webm": "audio/webm",
    ".m4a": "audio/mp4",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
}


def mime_for_audio(path: Path) -> str:
    return AUDIO_MIME_TYPES.get(path.suffix.lower(), "application/octet-stream")


def _parse_retry_after(header_val: Optional[str]) -> Optional[float]:
    if not header_val:
        return None
    try:
        secs = float(header_val.strip())
        if secs > 0:
            return min(secs, 15.0)
    except (ValueError, TypeError):
        return None
    return None


class SarvamQuotaError(RuntimeError):
    """Raised on HTTP 402 so sweeps stop cleanly instead of silently dropping clips."""


def load_sarvam_key(env_file: str | Path = ".env") -> str:
    """Read SARVAM_API_KEY from env or local .env without external dotenv dependency."""
    key = os.environ.get("SARVAM_API_KEY", "").strip()
    if key:
        return key
    p = Path(env_file)
    if p.exists():
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k.strip() == "SARVAM_API_KEY":
                return v.strip().strip('"').strip("'")
    return ""


class SarvamClient:
    def __init__(
        self,
        api_key: Optional[str] = None,
        cache: Optional[APICache] = None,
        base_url: str = SARVAM_BASE_URL,
        timeout_s: float = 45.0,
        max_retries: int = 3,
    ) -> None:
        self.api_key = (api_key if api_key is not None else load_sarvam_key()).strip()
        self.cache = cache
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    @property
    def configured(self) -> bool:
        return bool(self.api_key)

    def _headers(self) -> dict[str, str]:
        return {"api-subscription-key": self.api_key}

    def _post_with_retry(self, url: str, **kwargs: Any) -> httpx.Response:
        last_exc: Optional[Exception] = None
        with httpx.Client(timeout=self.timeout_s) as client:
            for attempt in range(self.max_retries + 1):
                try:
                    resp = client.post(url, headers=self._headers(), **kwargs)
                    if resp.status_code == 402:
                        raise SarvamQuotaError("Sarvam HTTP 402: insufficient quota / credits exhausted.")
                    if resp.status_code in (429, 500, 502, 503, 504) and attempt < self.max_retries:
                        retry_after = _parse_retry_after(getattr(resp, "headers", {}).get("Retry-After")) if resp.status_code == 429 else None
                        delay = retry_after if retry_after is not None else ((0.7 * (2 ** attempt)) + random.uniform(0.0, 0.35))
                        time.sleep(delay)
                        continue
                    return resp
                except SarvamQuotaError:
                    raise
                except Exception as exc:
                    last_exc = exc
                    if attempt < self.max_retries:
                        time.sleep((0.7 * (2 ** attempt)) + random.uniform(0.0, 0.35))
                        continue
        if last_exc is not None:
            raise last_exc
        raise RuntimeError(f"Sarvam request failed after {self.max_retries + 1} attempts")

    def speech_to_text(
        self,
        audio_path: str | Path,
        model: str = "saaras:v4",
        language_code: str = "hi-IN",
        mode: str = "transcribe",
        keyterms: Optional[list[str]] = None,
        duration_s: float = 6.0,
    ) -> TranscriptionResult:
        p = Path(audio_path)
        if not p.exists():
            return TranscriptionResult(provider="sarvam", model=model, error_type="FileNotFound", error_message=str(p), http_status=None)

        clean_kt = [t.strip() for t in (keyterms or []) if t.strip()][:50]
        params = {"language_code": language_code, "mode": mode, "keyterms": clean_kt}
        payload_hash = file_sha256(p)
        cache_key = make_cache_key("sarvam", model, params, payload_hash)

        if self.cache is not None:
            cached = self.cache.get(cache_key)
            if cached is not None:
                res = TranscriptionResult(**cached)
                res.cached = True
                return res

        if not self.configured:
            return TranscriptionResult(
                provider="sarvam",
                model=model,
                error_type="MissingAPIKey",
                error_message="SARVAM_API_KEY not set in environment or .env",
                http_status=None,
            )

        est_credits = round((max(duration_s, 1.0) / 60.0) * EST_CREDITS_PER_MIN_STT, 4)
        data: dict[str, Any] = {"model": model, "language_code": language_code, "mode": mode}
        if clean_kt:
            data["prompt"] = ", ".join(clean_kt)

        t0 = time.perf_counter()
        try:
            with open(p, "rb") as f:
                mime = mime_for_audio(p)
                resp = self._post_with_retry(
                    f"{self.base_url}/speech-to-text",
                    data=data,
                    files={"file": (p.name, f, mime)},
                )
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                return TranscriptionResult(
                    provider="sarvam",
                    model=model,
                    latency_ms=round(latency_ms, 1),
                    http_status=resp.status_code,
                    error_type=f"HTTP_{resp.status_code}",
                    error_message=resp.text[:240],
                )
            body = resp.json()
            text = str(body.get("transcript", "")).strip()
            result = TranscriptionResult(
                provider="sarvam",
                model=model,
                text=text,
                latency_ms=round(latency_ms, 1),
                http_status=200,
                cached=False,
                estimated_credits=est_credits,
                raw_meta={"language_code": body.get("language_code"), "request_id": body.get("request_id")},
            )
            if self.cache is not None:
                self.cache.set(cache_key, "sarvam", model, result.model_dump(), estimated_credits=est_credits)
            return result
        except SarvamQuotaError as exc:
            return TranscriptionResult(provider="sarvam", model=model, http_status=402, error_type="QuotaExhausted_402", error_message=str(exc))
        except Exception as exc:
            return TranscriptionResult(provider="sarvam", model=model, http_status=None, error_type=type(exc).__name__, error_message=str(exc)[:240])

    def translate(self, text: str, source_language_code: str = "auto", target_language_code: str = "en-IN", model: str = "mayura:v1") -> dict[str, Any]:
        params = {"src": source_language_code, "tgt": target_language_code}
        cache_key = make_cache_key("sarvam", model, params, text)
        if self.cache is not None:
            hit = self.cache.get(cache_key)
            if hit is not None:
                return {**hit, "cached": True}
        if not self.configured:
            return {"error": "MissingAPIKey"}
        resp = self._post_with_retry(
            f"{self.base_url}/translate",
            json={"input": text, "source_language_code": source_language_code, "target_language_code": target_language_code, "model": model},
        )
        if resp.status_code != 200:
            return {"error": f"HTTP_{resp.status_code}", "detail": resp.text[:200]}
        body = resp.json()
        est = round((len(text) / 1000.0) * EST_CREDITS_PER_1K_CHARS, 4)
        out = {"translated_text": body.get("translated_text", ""), "source_language_code": body.get("source_language_code")}
        if self.cache is not None:
            self.cache.set(cache_key, "sarvam", model, out, estimated_credits=est)
        return out

    def text_to_speech(self, text: str, target_language_code: str = "hi-IN", speaker: str = "aayan_hi_conversational", model: str = "bulbul:v4-flash") -> dict[str, Any]:
        clipped = text[:2400]
        params = {"tgt": target_language_code, "speaker": speaker}
        cache_key = make_cache_key("sarvam", model, params, clipped)
        if self.cache is not None:
            hit = self.cache.get(cache_key)
            if hit is not None:
                return {**hit, "cached": True}
        if not self.configured:
            return {"error": "MissingAPIKey"}
        resp = self._post_with_retry(
            f"{self.base_url}/text-to-speech",
            json={"text": clipped, "target_language_code": target_language_code, "speaker": speaker, "model": model},
        )
        if resp.status_code != 200:
            return {"error": f"HTTP_{resp.status_code}", "detail": resp.text[:200]}
        body = resp.json()
        est = round((len(clipped) / 1000.0) * EST_CREDITS_PER_1K_CHARS, 4)
        if self.cache is not None:
            self.cache.set(cache_key, "sarvam", model, body, estimated_credits=est)
        return body

    def chat_judge(self, system_prompt: str, user_prompt: str, model: str = "sarvam-105b", temperature: float = 0.0) -> dict[str, Any]:
        params = {"sys": system_prompt[:200], "temp": temperature}
        cache_key = make_cache_key("sarvam", model, params, user_prompt)
        if self.cache is not None and temperature == 0.0:
            hit = self.cache.get(cache_key)
            if hit is not None:
                return {**hit, "cached": True}
        if not self.configured:
            return {"error": "MissingAPIKey"}
        resp = self._post_with_retry(
            f"{self.base_url}/v2/chat/completions",
            json={
                "model": model,
                "temperature": temperature,
                "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
            },
        )
        if resp.status_code != 200:
            return {"error": f"HTTP_{resp.status_code}", "detail": resp.text[:200]}
        content = resp.json().get("choices", [{}])[0].get("message", {}).get("content", "")
        out = {"content": content}
        if self.cache is not None and temperature == 0.0:
            self.cache.set(cache_key, "sarvam", model, out, estimated_credits=0.05)
        return out


class SarvamSTTAdapter(ASRAdapter):
    provider = "sarvam"

    def __init__(self, client: SarvamClient, model: str = "saaras:v4") -> None:
        self.client = client
        self.model = model

    def transcribe(
        self,
        audio_path: str | Path,
        language_code: str = "hi-IN",
        keyterms: Optional[list[str]] = None,
        mode: str = "transcribe",
    ) -> TranscriptionResult:
        return self.client.speech_to_text(audio_path, model=self.model, language_code=language_code, mode=mode, keyterms=keyterms)
