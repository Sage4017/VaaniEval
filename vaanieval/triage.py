"""Zero-label Call Triage ranker ('Stop listening to 200 calls — listen to these 10 first')."""

from __future__ import annotations

from vaanieval.schemas import EvalResult, FailureBucket


def compute_triage_score(r: EvalResult) -> float:
    """Rank calls even when NO ground-truth transcript exists (Fourier + F0 uncertainty + disagreement)."""
    score = 0.0
    if r.failure_bucket == FailureBucket.SYSTEM_FAULT:
        score += 1.0
    elif r.is_failure:
        score += 0.55
    if r.deceptive_pass:
        score += 0.35

    if r.spectral is not None:
        if r.spectral.snr_est_db < 12.0:
            score += 0.45
        elif r.spectral.snr_est_db < 18.0:
            score += 0.22
        if r.spectral.high_freq_ratio < 0.002:
            score += 0.24
        if r.spectral.hum_50hz_zscore >= 3.5:
            score += 0.18
        if r.spectral.clipping_ratio >= 0.005:
            score += 0.20

    # Ambiguous statement vs question probability near 0.50 deserves human review!
    if r.question_prob is not None:
        ambiguity = max(0.0, 1.0 - 2.0 * abs(r.question_prob - 0.5))
        score += 0.28 * ambiguity

    # Cross-mode disagreement (e.g. transcribe vs codemix or keyterms OFF vs ON)
    score += 0.50 * min(1.0, max(0.0, r.disagreement_score))
    return round(float(score), 4)


def rank_calls_for_review(results: list[EvalResult], top_n: int = 12) -> list[EvalResult]:
    """Annotate triage_score on every EvalResult and return Top-N calls to listen to first."""
    for r in results:
        r.triage_score = compute_triage_score(r)
    ranked = sorted(results, key=lambda x: x.triage_score, reverse=True)
    return ranked[:top_n]
