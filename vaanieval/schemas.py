"""Shared Pydantic v2 data contracts for VaaniEval (frozen Track A/B interface)."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field


class FailureBucket(str, Enum):
    PASS = "PASS"
    HARMLESS_DRIFT = "HARMLESS_DRIFT"
    ACOUSTIC_FAIL = "ACOUSTIC_FAIL"
    LINGUISTIC_DOMAIN_FAIL = "LINGUISTIC_DOMAIN_FAIL"
    PROSODY_FLIP = "PROSODY_FLIP"
    SYSTEM_FAULT = "SYSTEM_FAULT"


class GuardAction(str, Enum):
    PROCEED = "PROCEED"
    CONFIRM = "CONFIRM"
    RETRY = "RETRY"
    ESCALATE = "ESCALATE"


class SpectralFeatures(BaseModel):
    """Analysis-only Fourier acoustic features extracted from real audio."""

    duration_s: float
    sample_rate: int = 16000
    rms_db: float
    snr_est_db: float = Field(description="Blind SNR from Welch PSD speech-vs-P15 noise floor")
    low_freq_ratio: float = Field(description="Energy < 300 Hz / total")
    phone_band_ratio: float = Field(description="Energy 300-3400 Hz / total")
    high_freq_ratio: float = Field(description="Energy > 3400 Hz / total (consonants/sibilants)")
    spectral_centroid_hz: float
    spectral_bandwidth_hz: float
    spectral_flatness: float = Field(description="0=tonal hum, 1=broadband noise")
    hum_50hz_zscore: float = Field(description="Max MAD z-score at 50/100/150 Hz Indian mains hum")
    clipping_ratio: float = Field(description="Fraction of samples with |x| >= 0.98")
    zero_crossing_rate: float
    tail_cutoff_ratio: float = Field(default=0.0, description="Final 80ms RMS / P85 speech RMS (>0.90 flags mid-word VAD cutoff)")


class ProsodyFeatures(BaseModel):
    """Speaker-normalized final-phrase F0 contour + prev_turn context."""

    speaker_median_f0_hz: float
    f0_terminal_slope_st_s: float = Field(description="Semitones/sec slope over final voiced window")
    f0_end_to_median_st: float = Field(description="Final pitch offset vs speaker baseline (semitones)")
    tail_energy_slope_db_s: float
    voicing_confidence: float = Field(ge=0.0, le=1.0)
    f0_contour_st: list[float] = Field(default_factory=list, description="Compact contour for charts")
    f0_times_s: list[float] = Field(default_factory=list)
    has_q_marker: bool = False
    prev_turn_echo_overlap: float = Field(default=0.0, ge=0.0, le=1.0)
    prev_turn_was_question: bool = False


class ClipRecord(BaseModel):
    """One real audio utterance in a VaaniEval manifest."""

    id: str
    source_dataset: str
    group_id: str = Field(description="Speaker/recording/session ID for leak-free GroupKFold")
    audio_path: Optional[str] = None
    language: str = "hi-IN"
    cohort_tag: str = "general"
    reference_text: str = ""
    prev_turn_text: str = ""
    prev_speaker_id: Optional[str] = None
    speaker_id: Optional[str] = None
    is_question: Optional[bool] = None
    code_mix_ratio: float = 0.0
    english_words: list[str] = Field(default_factory=list)
    keyterms: list[str] = Field(default_factory=list)
    critical_entities: list[dict[str, str]] = Field(default_factory=list)
    accepted_aliases: list[str] = Field(default_factory=list)
    dataset_type: str = "real"
    start_time: Optional[float] = None
    end_time: Optional[float] = None


class TranscriptionResult(BaseModel):
    """Output of any ASR adapter — typed errors prevent silent empty drops."""

    provider: str
    model: str
    text: str = ""
    latency_ms: float = 0.0
    ttfb_ms: Optional[float] = None
    http_status: Optional[int] = 200
    cached: bool = False
    error_type: Optional[str] = None
    error_message: Optional[str] = None
    estimated_credits: float = 0.0
    raw_meta: dict[str, Any] = Field(default_factory=dict)


class EvalResult(BaseModel):
    """Complete evaluation + Fourier + Prosody + Triage record for one clip."""

    clip: ClipRecord
    spectral: Optional[SpectralFeatures] = None
    prosody: Optional[ProsodyFeatures] = None
    transcription: Optional[TranscriptionResult] = None
    vanilla_wer: Optional[float] = None
    fair_wer: Optional[float] = None
    negation_mismatch: bool = False
    entity_mismatch: bool = False
    entity_report: dict[str, Any] = Field(default_factory=dict)
    question_mark_mismatch: bool = False
    acoustic_prosody_mismatch: bool = False
    prosody_evidence_source: Optional[str] = None
    prosody_flip: bool = False
    predicted_question: Optional[bool] = None
    question_prob: Optional[float] = None
    failure_bucket: FailureBucket = FailureBucket.PASS
    is_failure: bool = False
    deceptive_pass: bool = False
    disagreement_score: float = 0.0
    triage_score: float = 0.0
    guard_risk: Optional[float] = None
    guard_action: Optional[str] = None
    reasons: list[str] = Field(default_factory=list)
    recommended_fix: str = ""
    spectrogram_file: Optional[str] = None
    audio_public_url: Optional[str] = None
    psd_freqs_hz: list[float] = Field(default_factory=list)
    psd_db: list[float] = Field(default_factory=list)


class GuardDecision(BaseModel):
    """Runtime output of VaaniGuard.check(...) (< 50 ms on CPU)."""

    action: GuardAction
    risk_score: float = Field(ge=0.0, le=1.0)
    risk_threshold: float
    question_prob: Optional[float] = None
    ood_flagged: bool = False
    mahalanobis_d2: Optional[float] = None
    bucket_hint: FailureBucket = FailureBucket.PASS
    latency_ms: float = 0.0
    reasons: list[str] = Field(default_factory=list)
    suggested_reply: str = ""
    language: str = "hi-IN"
    verification_scope: str = "acoustic_and_conversational_risk_only"


class ConfidenceInterval(BaseModel):
    estimate: float
    low: float
    high: float
    n: int
    n_eff: Optional[float] = None
    method: str = "wilson_95"
    underpowered: bool = False


class CalibrationControl(BaseModel):
    id: str
    group: Literal["PASS", "SLOP", "ADVERSARIAL"]
    label_is_bad: bool
    category: str
    reference_text: str
    candidate_text: str
    language: str = "hi-IN"
    note: str = ""
    is_question_ref: Optional[bool] = None
    is_question_cand: Optional[bool] = None


class AutoFixKeyterm(BaseModel):
    term: str
    score: float
    failure_hits: int
    source: str
    example_clip_id: str
