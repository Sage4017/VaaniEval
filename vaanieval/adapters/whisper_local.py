"""Optional local faster-whisper baseline adapter (graceful fallback if uninstalled)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Optional

from vaanieval.adapters.base import ASRAdapter
from vaanieval.schemas import TranscriptionResult


class WhisperLocalAdapter(ASRAdapter):
    provider = "whisper_local"

    def __init__(self, model_size: str = "small") -> None:
        self.model = f"faster-whisper-{model_size}"
        self._model_size = model_size
        self._engine = None

    def _ensure_loaded(self) -> None:
        if self._engine is None:
            from faster_whisper import WhisperModel  # type: ignore

            self._engine = WhisperModel(self._model_size, device="cpu", compute_type="int8")

    def transcribe(
        self,
        audio_path: str | Path,
        language_code: str = "hi-IN",
        keyterms: Optional[list[str]] = None,
        mode: str = "transcribe",
    ) -> TranscriptionResult:
        try:
            self._ensure_loaded()
        except Exception as exc:
            return TranscriptionResult(
                provider=self.provider,
                model=self.model,
                error_type="OptionalDepMissing",
                error_message=f"Install faster-whisper via `pip install -e .[whisper]`: {exc}",
            )
        lang_short = language_code.split("-")[0] if language_code else None
        prompt = ", ".join(keyterms[:30]) if keyterms else None
        t0 = time.perf_counter()
        segments, _ = self._engine.transcribe(str(audio_path), language=lang_short, initial_prompt=prompt)
        text = " ".join(seg.text.strip() for seg in segments).strip()
        return TranscriptionResult(
            provider=self.provider,
            model=self.model,
            text=text,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            http_status=200,
        )
