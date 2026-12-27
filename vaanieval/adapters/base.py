"""Typed adapter interface so VaaniEval works on Sarvam, Whisper, or custom webhooks."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

from vaanieval.schemas import TranscriptionResult


class ASRAdapter(ABC):
    provider: str = "custom"
    model: str = "unknown"

    @abstractmethod
    def transcribe(
        self,
        audio_path: str | Path,
        language_code: str = "hi-IN",
        keyterms: Optional[list[str]] = None,
        mode: str = "transcribe",
    ) -> TranscriptionResult:
        """Transcribe an audio file and return typed TranscriptionResult (never swallow errors)."""
