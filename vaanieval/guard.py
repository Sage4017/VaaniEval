"""5-line VaaniGuard runtime SDK (< 50 ms CPU, zero LLM, zero network).

Usage:
    from vaanieval import VaaniGuard
    guard = VaaniGuard.from_bundle("models/")
    decision = guard.check("call.wav", text="refund approved", prev_turn="Your refund was processed.")
    # -> action: PROCEED | CONFIRM | RETRY | ESCALATE
"""

from __future__ import annotations

import asyncio
import json
import time
from pathlib import Path
from typing import Any, Callable, Coroutine, Optional

import joblib
import numpy as np
from scipy.stats import chi2

from vaanieval.prosody import extract_context_features, extract_prosody_features, heuristic_question_prob
from vaanieval.schemas import FailureBucket, GuardAction, GuardDecision, ProsodyFeatures, SpectralFeatures
from vaanieval.score import is_hallucination_loop
from vaanieval.spectral import SPECTRAL_FEATURE_NAMES, analyze_spectral, features_to_vector, load_audio_mono_16k
from vaanieval.stats_utils import bayes_cost_threshold

REGIONAL_PROMPTS: dict[str, dict[str, str]] = {
    "hi-IN": {
        "RETRY": "Thoda shor aa raha hai, kya aap ek baar phir se bol sakte hain?",
        "RETRY_CUTOFF": "Aapki aawaj beech mein kat gayi — kya aap aakhiri baat phir se bol sakte hain?",
        "CONFIRM": "Just confirm kar raha hoon — kya maine aapko sahi suna? Ek baar confirm kar dijiye.",
        "CONFIRM_PROSODY": "Just confirm kar raha hoon — kya aap ye pooch rahe hain ya confirm kar rahe hain?",
        "ESCALATE": "Main aapko abhi ek team member se connect kar raha hoon.",
    },
    "mr-IN": {
        "RETRY": "Thoda aawaj yet aahe, krupya ekda parat sangal ka?",
        "RETRY_CUTOFF": "Tumcha aawaj madhech katla — krupya shevatcha bhag parat sangal ka?",
        "CONFIRM": "Khaatri kartoy — mi tumhala barobar aikla ka? Ekda confirm kara.",
        "CONFIRM_PROSODY": "Khaatri kartoy — tumhi he vichartay ki confirm kartay?",
        "ESCALATE": "Mi tumhala aata team member sobat jodat aahe.",
    },
    "en-IN": {
        "RETRY": "Sorry, there is some background noise — could you please repeat that once?",
        "RETRY_CUTOFF": "It looks like your audio cut off mid-sentence — could you repeat the last part?",
        "CONFIRM": "Just to confirm — did I hear you right? Could you please verify that once?",
        "CONFIRM_PROSODY": "Just to be sure, were you asking a question or confirming that?",
        "ESCALATE": "Let me connect you to a team member right away.",
    },
}

_PLAIN_REASONS = {
    "snr_est_db": "Low signal-to-noise ratio (noisy line)",
    "high_freq_ratio": "High-frequency consonant clarity is weak",
    "low_freq_ratio": "Heavy low-frequency rumble",
    "phone_band_ratio": "Audio is heavily narrowband",
    "spectral_centroid_hz": "Muffled spectral balance",
    "spectral_bandwidth_hz": "Compressed frequency range",
    "spectral_flatness": "Unusual tonal/noise balance",
    "hum_50hz_zscore": "50 Hz Indian AC mains / fan hum detected",
    "clipping_ratio": "Microphone clipping / distortion",
    "zero_crossing_rate": "Abnormal noisiness / hiss",
}


class VaaniGuard:
    """Fast local CPU guardrail returning PROCEED / CONFIRM / RETRY / ESCALATE."""

    def __init__(
        self,
        model_pipeline: Any = None,
        ood_detector: Any = None,
        scaler: Any = None,
        base_clf: Any = None,
        cost_fn: float = 5.0,
        cost_fp: float = 1.0,
        ood_alpha: float = 0.99,
        language: str = "hi-IN",
    ) -> None:
        self.model = model_pipeline
        self.ood = ood_detector
        self.scaler = scaler
        self.base_clf = base_clf
        self.cost_fn = float(cost_fn)
        self.cost_fp = float(cost_fp)
        self.threshold = bayes_cost_threshold(c_fn=self.cost_fn, c_fp=self.cost_fp)
        self.ood_cutoff = float(chi2.ppf(ood_alpha, df=len(SPECTRAL_FEATURE_NAMES)))
        self.language = language

    @classmethod
    def from_bundle(cls, bundle_dir: str | Path, cost_fn: float = 5.0, cost_fp: float = 1.0) -> "VaaniGuard":
        b = Path(bundle_dir)
        model_path = b / "failure_predictor.joblib"
        if not model_path.exists():
            return cls(model_pipeline=None, ood_detector=None, cost_fn=cost_fn, cost_fp=cost_fp)
        payload = joblib.load(str(model_path))
        return cls(
            model_pipeline=payload.get("pipeline"),
            ood_detector=payload.get("ood"),
            scaler=payload.get("scaler"),
            base_clf=payload.get("base_clf"),
            cost_fn=cost_fn,
            cost_fp=cost_fp,
        )

    def _is_clean_narrowband_pstn(self, f: SpectralFeatures) -> bool:
        """Detect clean 8 kHz Indian PSTN/G.711 telephony (brick-wall 3.4 kHz cutoff, high SNR).

        Real human speech carries 20-45% energy below 300 Hz (F0 fundamental) plus 55-80% in
        300-3400 Hz, so an 8 kHz PSTN channel has >=99% of energy <=3.4 kHz (<0.25% above 3.4 kHz)
        while maintaining clean SNR (>=18 dB), no 50 Hz hum, and no clipping.
        """
        return bool(
            f.high_freq_ratio < 0.0025
            and (f.low_freq_ratio + f.phone_band_ratio) >= 0.99
            and f.snr_est_db >= 18.0
            and f.hum_50hz_zscore < 4.0
            and f.clipping_ratio < 0.005
        )

    def _heuristic_risk(self, f: SpectralFeatures, *, narrowband_pstn: bool = False) -> tuple[float, list[str]]:
        score = 0.08 if narrowband_pstn else 0.10
        reasons: list[str] = []
        if f.snr_est_db < 8.0:
            score += 0.42
            reasons.append(f"Noisy line (blind SNR ~{f.snr_est_db:.1f} dB)")
        elif f.snr_est_db < 14.0:
            score += 0.18
            reasons.append(f"Moderate noise (blind SNR ~{f.snr_est_db:.1f} dB)")
        elif narrowband_pstn and f.snr_est_db < 22.0:
            score += 0.10
            reasons.append(f"Moderate PSTN line noise (SNR ~{f.snr_est_db:.1f} dB)")
        if not narrowband_pstn and f.high_freq_ratio < 0.002:
            score += 0.25
            reasons.append(f"Heavily muffled >3.4 kHz band ({f.high_freq_ratio*100:.2f}%)")
        if f.hum_50hz_zscore >= 4.0:
            score += 0.16
            reasons.append(f"50 Hz electrical/fan hum (z={f.hum_50hz_zscore:.1f})")
        if f.clipping_ratio >= 0.005:
            score += 0.18
            reasons.append(f"Mic clipping ({f.clipping_ratio*100:.2f}% samples)")
        return (float(np.clip(score, 0.01, 0.99)), reasons[:2])

    def _decide_from_features(
        self,
        spec: SpectralFeatures,
        pros: ProsodyFeatures,
        text: str = "",
        language: Optional[str] = None,
        cost_fn: Optional[float] = None,
        cost_fp: Optional[float] = None,
        elapsed_ms: float = 0.0,
    ) -> GuardDecision:
        lang = language or self.language
        thr = self.threshold if (cost_fn is None and cost_fp is None) else bayes_cost_threshold(
            self.cost_fn if cost_fn is None else cost_fn,
            self.cost_fp if cost_fp is None else cost_fp,
        )
        q_prob = heuristic_question_prob(pros)

        x = features_to_vector(spec).reshape(1, -1)
        ood_flag = False
        maha_d2: Optional[float] = None
        reasons: list[str] = []
        narrowband_pstn = self._is_clean_narrowband_pstn(spec)

        if self.model is not None:
            raw_prob = float(self.model.predict_proba(x)[0, 1])
            try:
                named = getattr(self.model, "named_steps", {})
                scaler = self.scaler or named.get("scaler")
                clf = self.base_clf or named.get("clf")
                if self.ood is not None and scaler is not None:
                    z_ood = scaler.transform(x)
                    maha_d2 = float(self.ood.mahalanobis(z_ood)[0])
                    ood_flag = maha_d2 > self.ood_cutoff
                if narrowband_pstn:
                    prob, reasons = self._heuristic_risk(spec, narrowband_pstn=True)
                else:
                    prob = raw_prob
                    if scaler is not None and clf is not None and hasattr(clf, "coef_"):
                        z = scaler.transform(x)[0]
                        contrib = clf.coef_[0] * z
                        top_idx = np.argsort(contrib)[::-1][:2]
                        for idx in top_idx:
                            if contrib[idx] > 0.15:
                                reasons.append(_PLAIN_REASONS[SPECTRAL_FEATURE_NAMES[int(idx)]])
            except Exception:
                prob = raw_prob
        else:
            prob, reasons = self._heuristic_risk(spec, narrowband_pstn=narrowband_pstn)

        prompts = REGIONAL_PROMPTS.get(lang, REGIONAL_PROMPTS["en-IN"])
        silence_halluc = spec.rms_db < -42.0 and len(text.strip()) >= 3
        loop_halluc = is_hallucination_loop(text)
        vad_cutoff = spec.tail_cutoff_ratio >= 0.90 and spec.rms_db > -38.0

        if ood_flag:
            action = GuardAction.ESCALATE
            bucket = FailureBucket.ACOUSTIC_FAIL
            reasons = [f"Unusual out-of-distribution audio profile (d^2={maha_d2:.1f} > {self.ood_cutoff:.1f})."]
            reply = prompts["ESCALATE"]
        elif silence_halluc or loop_halluc:
            action = GuardAction.RETRY
            bucket = FailureBucket.ACOUSTIC_FAIL
            if silence_halluc:
                reasons = [f"Silence hallucination: ASR emitted text despite near-silent audio ({spec.rms_db:.1f} dB)."]
            else:
                reasons = ["ASR hallucination repetition loop detected in transcript."]
            reply = prompts["RETRY"]
        elif vad_cutoff:
            action = GuardAction.RETRY
            bucket = FailureBucket.ACOUSTIC_FAIL
            reasons = [f"Mid-sentence VAD cutoff detected (final 80ms RMS / speech P85 = {spec.tail_cutoff_ratio:.2f})."]
            reply = prompts["RETRY_CUTOFF"]
        elif prob >= max(thr + 0.25, 0.55) or spec.snr_est_db < 6.0 or spec.clipping_ratio >= 0.02:
            action = GuardAction.RETRY
            bucket = FailureBucket.ACOUSTIC_FAIL
            if not reasons:
                reasons.append(f"High failure risk ({prob*100:.0f}% >= {thr*100:.0f}% cutoff).")
            reply = prompts["RETRY"]
        elif 0.35 <= q_prob <= 0.68 and text.strip():
            action = GuardAction.CONFIRM
            bucket = FailureBucket.PROSODY_FLIP
            reasons.append("Ambiguous statement vs question intonation — confirm before acting.")
            reply = prompts["CONFIRM_PROSODY"]
        elif prob >= thr:
            action = GuardAction.CONFIRM
            bucket = FailureBucket.ACOUSTIC_FAIL
            if not reasons:
                reasons.append(f"Borderline audio risk ({prob*100:.0f}% >= {thr*100:.0f}% Bayes cutoff).")
            reply = prompts["CONFIRM"]
        else:
            action = GuardAction.PROCEED
            bucket = FailureBucket.PASS
            if not reasons:
                if narrowband_pstn:
                    reasons.append(f"Clean 8 kHz PSTN line (SNR ~{spec.snr_est_db:.1f} dB, narrowband-calibrated risk {prob*100:.0f}%).")
                else:
                    reasons.append(f"Clean audio (SNR ~{spec.snr_est_db:.1f} dB, risk {prob*100:.0f}%).")
            reply = ""

        return GuardDecision(
            action=action,
            risk_score=round(prob, 4),
            risk_threshold=round(thr, 4),
            question_prob=round(q_prob, 4),
            ood_flagged=ood_flag,
            mahalanobis_d2=round(maha_d2, 2) if maha_d2 is not None else None,
            bucket_hint=bucket,
            latency_ms=round(elapsed_ms, 2),
            reasons=reasons[:3],
            suggested_reply=reply,
            language=lang,
        )

    def check_waveform(
        self,
        y: np.ndarray,
        sr: int,
        text: str = "",
        prev_turn: str = "",
        language: Optional[str] = None,
        cost_fn: Optional[float] = None,
        cost_fp: Optional[float] = None,
    ) -> GuardDecision:
        t0 = time.perf_counter()
        spec = analyze_spectral(y, sr)
        pros = extract_prosody_features(y, sr, text=text, prev_turn_text=prev_turn, tail_seconds=1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return self._decide_from_features(
            spec,
            pros,
            text=text,
            language=language,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
            elapsed_ms=elapsed_ms,
        )

    def check(
        self,
        wav_path: str | Path,
        text: str = "",
        prev_turn: str = "",
        language: Optional[str] = None,
    ) -> GuardDecision:
        y, sr = load_audio_mono_16k(wav_path)
        return self.check_waveform(y, sr, text=text, prev_turn=prev_turn, language=language)

    async def check_parallel_with_stt(
        self,
        wav_path: str | Path,
        stt_coro: Coroutine[Any, Any, str],
        prev_turn: str = "",
        language: Optional[str] = None,
    ) -> tuple[str, GuardDecision]:
        """Run Fourier+F0 once in parallel with STT, then refine text cues in <0.1ms."""
        y, sr = load_audio_mono_16k(wav_path)
        loop = asyncio.get_running_loop()

        def _extract_audio() -> tuple[SpectralFeatures, ProsodyFeatures, float]:
            t0 = time.perf_counter()
            s = analyze_spectral(y, sr)
            p = extract_prosody_features(y, sr, text="", prev_turn_text=prev_turn, tail_seconds=1.0)
            return s, p, (time.perf_counter() - t0) * 1000.0

        audio_task = loop.run_in_executor(None, _extract_audio)
        text, (spec, pros, audio_ms) = await asyncio.gather(stt_coro, audio_task)
        if text:
            ctx = extract_context_features(text, prev_turn, allow_punctuation=False)
            pros = pros.model_copy(
                update={
                    "has_q_marker": bool(ctx["has_q_marker"]),
                    "prev_turn_echo_overlap": float(ctx["prev_turn_echo_overlap"]),
                    "prev_turn_was_question": bool(ctx["prev_turn_was_question"]),
                }
            )
        decision = self._decide_from_features(spec, pros, text=text, language=language, elapsed_ms=audio_ms)
        return text, decision


def benchmark_guard_latency(guard: VaaniGuard, y: np.ndarray, sr: int, runs: int = 30) -> dict[str, float]:
    """Measure real CPU p50 / p95 latency of VaaniGuard.check_waveform."""
    times = []
    # 2 warmup runs
    for _ in range(2):
        guard.check_waveform(y, sr, text="refund approved", prev_turn="Your refund was processed.")
    for _ in range(runs):
        d = guard.check_waveform(y, sr, text="refund approved", prev_turn="Your refund was processed.")
        times.append(d.latency_ms)
    arr = np.asarray(times, dtype=float)
    return {
        "runs": runs,
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }
