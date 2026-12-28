"""Validation harness for the blind SNR proxy estimate in vaanieval/spectral.py.

Measures estimation error (bias and MAE) across controlled signals with known
injected SNR levels (stationary white noise and non-stationary burst noise),
plus documents known failure modes (pure silence, continuous tone, no pauses).

NOTE: Synthetic signals are used ONLY here to validate the spectral estimator
and are never mixed into real-speech evaluation cohorts.

Usage:
    python scripts/validate_snr.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from vaanieval.spectral import analyze_spectral


def _make_speech_like_envelope(sr: int = 16000, duration_s: float = 4.0, seed: int = 42) -> np.ndarray:
    """Create a voiced harmonic signal with realistic speech pauses (~35% silence)."""
    rng = np.random.default_rng(seed)
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    carrier = (
        0.5 * np.sin(2.0 * np.pi * 165.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 330.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 660.0 * t)
    )
    # Build alternating active (~0.6s) and pause (~0.35s) segments
    env = np.zeros(n, dtype=np.float64)
    pos = 0
    active = True
    while pos < n:
        seg_len = int(sr * (0.55 if active else 0.35))
        end = min(n, pos + seg_len)
        if active:
            ramp = np.ones(end - pos, dtype=np.float64)
            fade = min(int(0.02 * sr), len(ramp) // 4)
            if fade > 0:
                ramp[:fade] = np.linspace(0.0, 1.0, fade)
                ramp[-fade:] = np.linspace(1.0, 0.0, fade)
            env[pos:end] = ramp * rng.uniform(0.75, 1.0)
        pos = end
        active = not active
    return (0.25 * carrier * env).astype(np.float64)


def _inject_noise_at_snr(clean: np.ndarray, target_snr_db: float, rng: np.random.Generator, non_stationary: bool = False) -> np.ndarray:
    active_mask = np.abs(clean) > 1e-3
    sig_power = float(np.mean(clean[active_mask] ** 2)) if np.any(active_mask) else float(np.mean(clean ** 2))
    noise = rng.standard_normal(len(clean))
    if non_stationary:
        # Modulate noise amplitude slowly to simulate passing traffic / fan bursts
        t = np.linspace(0.0, 1.0, len(clean), endpoint=False)
        noise = noise * (0.4 + 1.2 * (0.5 * (1.0 + np.sin(2.0 * np.pi * 1.3 * t))))
    cur_noise_power = float(np.mean(noise ** 2)) + 1e-18
    target_noise_power = sig_power / (10.0 ** (target_snr_db / 10.0))
    scaled_noise = noise * np.sqrt(target_noise_power / cur_noise_power)
    return np.clip(clean + scaled_noise, -1.0, 1.0).astype(np.float32)


def run_validation(snr_levels: list[float] | None = None) -> dict:
    sr = 16000
    levels = snr_levels or [0.0, 5.0, 10.0, 15.0, 20.0, 30.0]
    rng = np.random.default_rng(42)
    clean = _make_speech_like_envelope(sr=sr, duration_s=4.0, seed=42)

    stationary_rows = []
    non_stationary_rows = []
    for target in levels:
        y_stat = _inject_noise_at_snr(clean, target, rng, non_stationary=False)
        est_stat = analyze_spectral(y_stat, sr).snr_est_db
        stationary_rows.append(
            {"target_snr_db": target, "estimated_snr_db": est_stat, "error_db": round(est_stat - target, 2)}
        )

        y_nonstat = _inject_noise_at_snr(clean, target, rng, non_stationary=True)
        est_nonstat = analyze_spectral(y_nonstat, sr).snr_est_db
        non_stationary_rows.append(
            {"target_snr_db": target, "estimated_snr_db": est_nonstat, "error_db": round(est_nonstat - target, 2)}
        )

    # Documented edge/failure modes
    silence = np.zeros(sr * 2, dtype=np.float32)
    t = np.linspace(0.0, 2.0, sr * 2, endpoint=False)
    continuous_tone = (0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    failure_modes = {
        "pure_silence_est_db": analyze_spectral(silence, sr).snr_est_db,
        "continuous_tone_no_pauses_est_db": analyze_spectral(continuous_tone, sr).snr_est_db,
    }

    def _summary(rows: list[dict]) -> dict:
        errs = np.asarray([r["error_db"] for r in rows], dtype=float)
        return {"mae_db": round(float(np.mean(np.abs(errs))), 2), "bias_db": round(float(np.mean(errs)), 2)}

    return {
        "metric": "blind_snr_est_db_proxy",
        "method": "P85 active-frame energy / P15 noise-floor energy ratio (dB)",
        "cohort_type": "synthetic_validation_only",
        "stationary_white_noise": {"summary": _summary(stationary_rows), "levels": stationary_rows},
        "non_stationary_noise": {"summary": _summary(non_stationary_rows), "levels": non_stationary_rows},
        "known_failure_modes": failure_modes,
        "caveat": (
            "Blind SNR (snr_est_db) is a proxy estimate, not ground-truth SNR. "
            "It assumes at least ~15% pauses/noise frames and can under-estimate SNR on continuous speech/music."
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Validate VaaniEval blind SNR proxy against known injected noise.")
    p.add_argument("--out", default="")
    args = p.parse_args()
    report = run_validation()
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
