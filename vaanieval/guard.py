"""VaaniGuard runtime acoustic & conversational risk guard (CPU, zero LLM, zero network).

Scope & limitations:
- VaaniGuard operates WITHOUT a reference transcript at inference time.
- It CAN detect: low blind SNR (proxy), muffled high-frequency band, 50/100/150 Hz hum,
  clipping, mid-sentence VAD cutoffs, silence hallucinations, ASR repetition loops,
  OOD spectral profiles, and ambiguous intonation cues (from F0 + prev_turn context).
- It CANNOT independently verify semantic transcript correctness (e.g., whether a spoken
  OTP changed from "502" to "520" or whether a negation like "mat" was dropped) unless
  an external reference transcript or equivalent semantic verification source is supplied.
- Parallel execution via `check_parallel_with_stt` hides guard latency only when STT
  latency exceeds guard latency; it does not guarantee zero added latency in every workload.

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


class _PortableLinearModel:
    """Pure-NumPy linear/logistic model loaded from JSON weights (no pickle/sklearn drift)."""

    def __init__(self, weights: dict[str, Any]) -> None:
        self.mean = np.asarray(weights["scaler_mean"], dtype=np.float64)
        self.scale = np.asarray(weights["scaler_scale"], dtype=np.float64)
        self.coef = np.asarray(weights["coef"], dtype=np.float64)
        self.intercept = float(weights["intercept"])
        self.ood_loc = np.asarray(weights["ood_location"], dtype=np.float64)
        self.ood_prec = np.asarray(weights["ood_precision"], dtype=np.float64)
        self.features = list(weights.get("features", SPECTRAL_FEATURE_NAMES))
        # Optional Platt calibration averages across group folds: list of {a, b}
        self.platt_folds: list[dict[str, float]] = list(weights.get("platt_folds", []))

    def transform(self, x: np.ndarray) -> np.ndarray:
        safe_scale = np.where(self.scale == 0.0, 1.0, self.scale)
        return (x - self.mean) / safe_scale

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_arr = np.asarray(x, dtype=np.float64)
        if self.platt_folds:
            fold_probs = []
            for fold in self.platt_folds:
                f_mean = np.asarray(fold["scaler_mean"], dtype=np.float64)
                f_scale = np.where(np.asarray(fold["scaler_scale"], dtype=np.float64) == 0.0, 1.0, np.asarray(fold["scaler_scale"], dtype=np.float64))
                f_coef = np.asarray(fold["coef"], dtype=np.float64)
                f_int = float(fold["intercept"])
                raw_logit = ((x_arr - f_mean) / f_scale) @ f_coef + f_int
                cal_logit = float(fold["platt_a"]) * raw_logit + float(fold["platt_b"])
                # sklearn SigmoidCalibration uses 1 / (1 + exp(a * f + b))
                fold_probs.append(1.0 / (1.0 + np.exp(np.clip(cal_logit, -30.0, 30.0))))
            p1 = np.mean(np.vstack(fold_probs), axis=0)
        else:
            z = self.transform(x_arr)
            logit = z @ self.coef + self.intercept
            p1 = 1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0)))
        return np.column_stack([1.0 - p1, p1])

    def mahalanobis(self, z: np.ndarray) -> np.ndarray:
        diff = np.asarray(z, dtype=np.float64) - self.ood_loc
        return np.einsum("ij,jk,ik->i", diff, self.ood_prec, diff)


def export_portable_weights(bundle_dir: str | Path, out_path: Optional[str | Path] = None) -> Path:
    """Export an existing failure_predictor.joblib bundle to pickle-free model_weights.json."""
    b = Path(bundle_dir)
    joblib_path = b / "failure_predictor.joblib"
    target = Path(out_path) if out_path else (b / "model_weights.json")
    payload = joblib.load(str(joblib_path))
    scaler = payload["scaler"]
    base_clf = payload["base_clf"]
    ood = payload["ood"]
    pipe = payload.get("pipeline")

    platt_folds: list[dict[str, Any]] = []
    for cc in getattr(pipe, "calibrated_classifiers_", []):
        est = getattr(cc, "estimator", None)
        calibrators = getattr(cc, "calibrators", [])
        if est is None or not calibrators or not hasattr(est, "named_steps"):
            continue
        f_scaler = est.named_steps.get("scaler")
        f_clf = est.named_steps.get("clf")
        cal = calibrators[0]
        if f_scaler is None or f_clf is None or not hasattr(cal, "a_") or not hasattr(cal, "b_"):
            continue
        platt_folds.append(
            {
                "scaler_mean": [float(v) for v in f_scaler.mean_],
                "scaler_scale": [float(v) for v in f_scaler.scale_],
                "coef": [float(v) for v in f_clf.coef_[0]],
                "intercept": float(f_clf.intercept_[0]),
                "platt_a": float(cal.a_),
                "platt_b": float(cal.b_),
            }
        )

    data = {
        "format": "vaanieval_portable_lr_v1",
        "features": list(payload.get("features", SPECTRAL_FEATURE_NAMES)),
        "label_source": payload.get("label_source", "unknown"),
        "platt_calibrated": bool(payload.get("platt_calibrated", False)),
        "scaler_mean": [float(v) for v in scaler.mean_],
        "scaler_scale": [float(v) for v in scaler.scale_],
        "coef": [float(v) for v in base_clf.coef_[0]],
        "intercept": float(base_clf.intercept_[0]),
        "ood_location": [float(v) for v in ood.location_],
        "ood_precision": [[float(v) for v in row] for row in ood.precision_],
        "platt_folds": platt_folds,
    }
    target.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return target


class VaaniGuard:
    """Local CPU acoustic & conversational risk guard (PROCEED / CONFIRM / RETRY / ESCALATE).

    Does NOT verify semantic transcript correctness against a reference at inference time.
    """

    CAN_DETECT: tuple[str, ...] = (
        "low_blind_snr_estimate",
        "muffled_high_frequency_band",
        "hum_50hz_mains",
        "mic_clipping",
        "vad_mid_sentence_cutoff",
        "silence_hallucination",
        "asr_repetition_loop",
        "ood_spectral_profile",
        "ambiguous_intonation_cue",
    )
    CANNOT_DETECT_WITHOUT_REFERENCE: tuple[str, ...] = (
        "otp_or_digit_substitution",
        "dropped_negation_without_reference",
        "proper_noun_or_brand_swap",
        "semantic_entity_swap",
    )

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
        json_path = b / "model_weights.json"
        if json_path.exists():
            weights = json.loads(json_path.read_text(encoding="utf-8"))
            portable = _PortableLinearModel(weights)
            return cls(
                model_pipeline=portable,
                ood_detector=portable,
                scaler=portable,
                base_clf=None,
                cost_fn=cost_fn,
                cost_fp=cost_fp,
            )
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
            prob = raw_prob
            try:
                if isinstance(self.model, _PortableLinearModel):
                    z = self.model.transform(x)[0]
                    maha_d2 = float(self.model.mahalanobis(z.reshape(1, -1))[0])
                    ood_flag = maha_d2 > self.ood_cutoff
                    if narrowband_pstn:
                        prob, reasons = self._heuristic_risk(spec, narrowband_pstn=True)
                    else:
                        contrib = self.model.coef * z
                        top_idx = np.argsort(contrib)[::-1][:2]
                        for idx in top_idx:
                            if contrib[idx] > 0.15:
                                reasons.append(_PLAIN_REASONS[SPECTRAL_FEATURE_NAMES[int(idx)]])
                else:
                    named = getattr(self.model, "named_steps", {})
                    scaler = self.scaler or named.get("scaler")
                    clf = self.base_clf or named.get("clf")
                    if self.ood is not None and scaler is not None:
                        z_ood = scaler.transform(x)
                        maha_d2 = float(self.ood.mahalanobis(z_ood)[0])
                        ood_flag = maha_d2 > self.ood_cutoff
                    if narrowband_pstn:
                        prob, reasons = self._heuristic_risk(spec, narrowband_pstn=True)
                    elif scaler is not None and clf is not None and hasattr(clf, "coef_"):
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
            verification_scope="acoustic_and_conversational_risk_only",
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
        """Run Fourier+F0 once concurrently with STT, then refine text cues in <0.1ms.

        Note: Hides guard latency only when STT duration exceeds guard CPU duration;
        does not guarantee zero added latency on fast/local STT or CPU-contended hosts.
        """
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
