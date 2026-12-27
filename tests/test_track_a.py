"""Offline unit tests for Track A (Fourier spectral, F0 prosody, stats, ML, VaaniGuard)."""

from __future__ import annotations

import numpy as np
from scipy.stats import chi2

from vaanieval.guard import VaaniGuard
from vaanieval.prosody import extract_context_features, extract_prosody_features
from vaanieval.spectral import analyze_spectral
from vaanieval.stats_utils import (
    bayes_cost_threshold,
    benjamini_hochberg,
    beta_binomial_shrink,
    cohens_kappa,
    effective_sample_size,
    exact_mcnemar_test,
    rule_of_three_upper,
    three_state_ci_gate,
    wilson_ci,
)


def _tone(freq_hz: float, dur_s: float = 2.0, sr: int = 16000, amp: float = 0.4) -> np.ndarray:
    t = np.linspace(0, dur_s, int(dur_s * sr), endpoint=False)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_spectral_detects_50hz_hum_and_band_ratios():
    sr = 16000
    clean_speech_like = _tone(1000.0, dur_s=2.5, sr=sr, amp=0.3)
    f_clean = analyze_spectral(clean_speech_like, sr)
    assert f_clean.phone_band_ratio > 0.90
    assert f_clean.high_freq_ratio < 0.05
    assert f_clean.hum_50hz_zscore < 3.0

    with_hum = clean_speech_like + _tone(50.0, dur_s=2.5, sr=sr, amp=0.15)
    f_hum = analyze_spectral(with_hum, sr)
    assert f_hum.hum_50hz_zscore > 4.0

    high_freq = _tone(5000.0, dur_s=2.0, sr=sr, amp=0.3)
    assert analyze_spectral(high_freq, sr).high_freq_ratio > 0.90


def test_prosody_distinguishes_rising_vs_falling_pitch():
    sr = 16000
    dur = 1.6
    t = np.linspace(0, dur, int(dur * sr), endpoint=False)
    # Rising pitch (question contour: 160 Hz -> 260 Hz over end)
    f_rise = 160.0 + 100.0 * np.clip((t - 0.8) / 0.8, 0.0, 1.0)
    phase_r = 2.0 * np.pi * np.cumsum(f_rise) / sr
    y_rise = (0.4 * np.sin(phase_r) + 0.15 * np.sin(2 * phase_r)).astype(np.float32)

    # Falling pitch (statement contour: 200 Hz -> 125 Hz over end)
    f_fall = 200.0 - 75.0 * np.clip((t - 0.8) / 0.8, 0.0, 1.0)
    phase_f = 2.0 * np.pi * np.cumsum(f_fall) / sr
    y_fall = (0.4 * np.sin(phase_f) + 0.15 * np.sin(2 * phase_f)).astype(np.float32)

    p_rise = extract_prosody_features(y_rise, sr, text="refund approved", prev_turn_text="Your refund was processed.")
    p_fall = extract_prosody_features(y_fall, sr, text="refund approved", prev_turn_text="Did manager clear ticket?")
    assert p_rise.f0_terminal_slope_st_s > p_fall.f0_terminal_slope_st_s
    assert p_rise.f0_terminal_slope_st_s > 2.0
    assert p_fall.f0_terminal_slope_st_s < -1.0
    assert p_rise.prev_turn_echo_overlap > 0.0
    assert p_fall.prev_turn_was_question is True


def test_stats_utils_core_identities():
    p, lo, hi = wilson_ci(0, 20)
    assert p == 0.0 and lo == 0.0 and hi >= rule_of_three_upper(20) - 1e-6

    n_eff_clustered = effective_sample_size(["A"] * 100 + ["B"] * 100, icc=0.15)
    n_eff_diverse = effective_sample_size([f"S{i}" for i in range(40) for _ in range(5)], icc=0.15)
    assert n_eff_diverse > n_eff_clustered * 5

    mc = exact_mcnemar_test([True, True, False, False, False, False], [True, True, True, True, True, True])
    assert mc["b_a_only"] == 0 and mc["c_b_only"] == 4 and mc["delta"] > 0

    adj = benjamini_hochberg([0.01, 0.04, 0.20, 0.80])
    assert len(adj) == 4 and adj[0] <= adj[1] <= adj[2] <= adj[3] <= 1.0

    shrunk = beta_binomial_shrink(k=2, n=4, global_rate=0.20, strength=10.0)
    assert 0.20 < shrunk["shrunk_rate"] < 0.50

    assert abs(bayes_cost_threshold(5.0, 1.0) - (1.0 / 6.0)) < 1e-6
    assert cohens_kappa([1, 0, 1, 0], [1, 0, 1, 0]) == 1.0

    gate = three_state_ci_gate([True] * 20, [True] * 20, [f"g{i}" for i in range(20)])
    assert gate["status"] == "INCONCLUSIVE" and gate["exit_code"] == 0


def test_vaaniguard_latency_budget():
    y = _tone(440.0, dur_s=2.0, sr=16000, amp=0.35)
    guard = VaaniGuard()
    d = guard.check_waveform(y, 16000, text="refund approved", prev_turn="Your refund processed.")
    assert d.action.value in ("PROCEED", "CONFIRM", "RETRY", "ESCALATE")
    assert d.latency_ms < 250.0
    assert chi2.ppf(0.99, df=10) > 20.0
