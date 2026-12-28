"""End-to-end runner combining real audio Fourier analysis, F0 prosody, optional ASR, and triage."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Optional

from vaanieval.adapters.base import ASRAdapter
from vaanieval.cache import EST_CREDITS_PER_MIN_STT
from vaanieval.prosody import extract_prosody_features, heuristic_question_prob
from vaanieval.schemas import ClipRecord, EvalResult, FailureBucket
from vaanieval.score import evaluate_result
from vaanieval.spectral import analyze_spectral, extract_psd_curve, load_audio_mono_16k, render_spectrogram_png
from vaanieval.stats_utils import (
    beta_binomial_shrink,
    cluster_bootstrap_ci,
    effective_sample_size,
    estimate_icc,
    percentile_summary,
    wilson_ci,
)
from vaanieval.triage import rank_calls_for_review


def estimate_run_credits(clips: list[ClipRecord], avg_dur_s: float = 6.0) -> float:
    total_s = sum((c.end_time - c.start_time) if (c.start_time is not None and c.end_time is not None) else avg_dur_s for c in clips)
    return round((total_s / 60.0) * EST_CREDITS_PER_MIN_STT, 3)


def summarize_results(results: list[EvalResult]) -> dict:
    n = len(results)
    if n == 0:
        return {"n": 0}
    groups = [r.clip.group_id for r in results]
    fail_vec = [1.0 if r.is_failure else 0.0 for r in results]
    est_icc = estimate_icc(fail_vec, groups)
    n_eff = effective_sample_size(groups, icc=est_icc if est_icc > 0 else 0.15)
    buckets = Counter(r.failure_bucket.value for r in results)
    latencies = [r.transcription.latency_ms for r in results if r.transcription and r.transcription.latency_ms > 0]
    snrs = [r.spectral.snr_est_db for r in results if r.spectral]
    hf_ratios = [r.spectral.high_freq_ratio for r in results if r.spectral]
    hums = sum(1 for r in results if r.spectral and r.spectral.hum_50hz_zscore >= 4.0)

    has_asr = any(r.transcription is not None and not r.transcription.error_type for r in results)
    fails = sum(1 for r in results if r.is_failure)
    n_groups = len(set(groups))
    # Primary interval: speaker-level cluster bootstrap (respects within-speaker correlation)
    cb_rate, cb_low, cb_high = cluster_bootstrap_ci(
        fail_vec, groups, n_boot=2000, alpha=0.05, seed=42
    )
    # Reference interval: raw clip-count Wilson CI (assumes independent clips)
    ind_ci = wilson_ci(fails, n)
    global_rate = fails / n

    cohorts: dict[str, dict] = {}
    cohort_names = sorted({r.clip.cohort_tag for r in results})
    for cname in cohort_names:
        sub = [r for r in results if r.clip.cohort_tag == cname]
        sk = sum(1 for r in sub if r.is_failure)
        cohorts[cname] = beta_binomial_shrink(sk, len(sub), global_rate)

    return {
        "n": n,
        "n_clips": n,
        "n_groups": n_groups,
        "estimated_icc": round(est_icc, 4),
        "n_eff": round(n_eff, 1),
        "has_live_asr": has_asr,
        "bucket_counts": dict(buckets),
        "failure_rate": {
            "rate": round(cb_rate, 4),
            "ci_low": round(cb_low, 4),
            "ci_high": round(cb_high, 4),
            "method": "cluster_bootstrap_95",
            "resampling_unit": "group_id",
            "n_boot": 2000,
            "n_clips": n,
            "n_groups": n_groups,
            "n_eff": round(n_eff, 1),
        },
        "failure_rate_independent_wilson": {
            "rate": round(ind_ci[0], 4),
            "ci_low": round(ind_ci[1], 4),
            "ci_high": round(ind_ci[2], 4),
            "method": "wilson_95_assumes_independent_clips",
        },
        "cohorts_eb": cohorts,
        "acoustic_summary": {
            "median_snr_db": round(float(sorted(snrs)[len(snrs) // 2]), 2) if snrs else None,
            "median_hf_ratio": round(float(sorted(hf_ratios)[len(hf_ratios) // 2]), 4) if hf_ratios else None,
            "hum_detected_count": hums,
        },
        "latency_ms": percentile_summary(latencies),
    }


def run_evaluation(
    clips: list[ClipRecord],
    adapter: Optional[ASRAdapter] = None,
    keyterms_override: Optional[list[str]] = None,
    use_clip_keyterms: bool = False,
    spectrogram_dir: Optional[str | Path] = None,
    out_json: Optional[str | Path] = None,
    mode: str = "transcribe",
) -> dict:
    """Analyze every real clip with Fourier + F0 prosody and optionally run ASR + scoring."""
    results: list[EvalResult] = []
    spec_dir = Path(spectrogram_dir) if spectrogram_dir else None

    for clip in clips:
        spec = None
        pros = None
        psd_f: list[float] = []
        psd_db: list[float] = []
        spec_file: Optional[str] = None
        if clip.audio_path and Path(clip.audio_path).exists():
            y, sr = load_audio_mono_16k(clip.audio_path)
            spec = analyze_spectral(y, sr)
            pros = extract_prosody_features(y, sr, text=clip.reference_text, prev_turn_text=clip.prev_turn_text)
            psd_f, psd_db = extract_psd_curve(y, sr, n_points=64)
            if spec_dir is not None:
                png = spec_dir / f"{clip.id}.png"
                render_spectrogram_png(y, sr, png, features=spec, title=clip.id)
                spec_file = png.name

        q_prob = heuristic_question_prob(pros) if pros is not None else None
        pred_q = (q_prob >= 0.5) if q_prob is not None else None

        if adapter is not None and clip.audio_path and Path(clip.audio_path).exists():
            kts = keyterms_override if keyterms_override is not None else (clip.keyterms if use_clip_keyterms else None)
            tx = adapter.transcribe(clip.audio_path, language_code=clip.language, keyterms=kts, mode=mode)
            # Grade saaras:v4's actual output punctuation (not our heuristic pred_q!)
            er = evaluate_result(clip, tx, spectral=spec, prosody=pros, predicted_question=None)
            er.predicted_question = pred_q
            er.question_prob = round(q_prob, 4) if q_prob is not None else None
        else:
            # Analysis-only mode (zero API credits burned!)
            reasons = []
            fix = "Clean audio profile — run live ASR with `SARVAM_API_KEY` to score transcript."
            bucket = FailureBucket.PASS
            if spec is not None:
                if spec.snr_est_db < 16.0:
                    reasons.append(f"Lower blind SNR (~{spec.snr_est_db:.1f} dB).")
                if spec.high_freq_ratio < 0.002:
                    reasons.append(f"Heavily muffled >3.4 kHz band ({spec.high_freq_ratio*100:.2f}%).")
                if spec.hum_50hz_zscore >= 4.0:
                    reasons.append(f"50 Hz electrical/fan hum detected (z={spec.hum_50hz_zscore:.1f}).")
                if reasons:
                    bucket = FailureBucket.ACOUSTIC_FAIL
                    fix = "Candidate for VaaniGuard RETRY / acoustic check."
            if pros is not None and clip.is_question is not None and pred_q is not None and pred_q != clip.is_question:
                reasons.append(f"Heuristic F0+context predicted {'?' if pred_q else '.'} vs true {'?' if clip.is_question else '.'}.")
            er = EvalResult(
                clip=clip,
                spectral=spec,
                prosody=pros,
                predicted_question=pred_q,
                question_prob=round(q_prob, 4) if q_prob is not None else None,
                failure_bucket=bucket,
                is_failure=False,
                reasons=reasons or ["Real audio analyzed via STFT + Welch PSD + speaker-normalized F0."],
                recommended_fix=fix,
            )

        er.spectrogram_file = spec_file
        er.psd_freqs_hz = psd_f
        er.psd_db = psd_db
        results.append(er)

    ranked_top = rank_calls_for_review(results, top_n=12)
    payload = {
        "summary": summarize_results(results),
        "top_triage_ids": [r.clip.id for r in ranked_top],
        "results": [r.model_dump() for r in results],
    }
    if out_json:
        p = Path(out_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return payload
