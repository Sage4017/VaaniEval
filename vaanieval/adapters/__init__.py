"""Pluggable ASR / Voice-Agent adapters for VaaniEval."""

from vaanieval.adapters.base import ASRAdapter
from vaanieval.adapters.sarvam import SarvamClient, SarvamSTTAdapter

__all__ = ["ASRAdapter", "SarvamClient", "SarvamSTTAdapter"]
