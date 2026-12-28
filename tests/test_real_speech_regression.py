"""Real-speech regression checks on bundled CC-BY-4.0 Indian speech samples.

Provenance & licensing:
- `web/public/demo/audio/diar_hi_*.mp3`: CC-BY-4.0 from `sarvamai/indic-diarbench` (Hindi)
- `web/public/demo/audio/diar_ma_*.mp3`: CC-BY-4.0 from `sarvamai/indic-diarbench` (Marathi)
- `web/public/demo/audio/mucs_*.mp3`: CC-BY-4.0 from `dianavdavidson/MUCS-Hinglish` (Hinglish)

Speaker/session identities are preserved in clip IDs for split hygiene.
These tests skip gracefully when neither `soundfile` nor `ffmpeg` can decode MP3.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from vaanieval.guard import VaaniGuard
from vaanieval.prosody import extract_prosody_features
from vaanieval.spectral import analyze_spectral, load_audio_mono_16k

DEMO_AUDIO_DIR = Path("web/public/demo/audio")


def _load_real_clip(path: Path) -> tuple[np.ndarray, int]:
    try:
        return load_audio_mono_16k(path)
    except Exception as exc:
        pytest.skip(f"Skipping real-speech MP3 test (decoder unavailable): {exc}")


@pytest.mark.parametrize(
    "pattern,label",
    [
        ("diar_hi_*.mp3", "hindi"),
        ("diar_ma_*.mp3", "marathi"),
        ("mucs_*.mp3", "hinglish"),
    ],
)
def test_real_speech_spectral_and_prosody_outputs_are_finite(pattern: str, label: str):
    clips = sorted(DEMO_AUDIO_DIR.glob(pattern))
    if not clips:
        pytest.skip(f"No bundled {label} MP3 clips found matching {pattern}")

    sample = clips[0]
    y, sr = _load_real_clip(sample)
    assert sr == 16000
    assert len(y) > sr // 4, f"Unexpectedly short real clip: {sample.name}"

    spec = analyze_spectral(y, sr)
    assert np.isfinite(spec.snr_est_db)
    assert -5.0 <= spec.snr_est_db <= 50.0
    assert 0.0 <= spec.low_freq_ratio <= 1.0
    assert 0.0 <= spec.phone_band_ratio <= 1.0
    assert 0.0 <= spec.high_freq_ratio <= 1.0
    assert abs((spec.low_freq_ratio + spec.phone_band_ratio + spec.high_freq_ratio) - 1.0) < 0.05
    assert 0.0 <= spec.hum_50hz_zscore <= 30.0
    assert 0.0 <= spec.tail_cutoff_ratio <= 2.0

    pros = extract_prosody_features(y, sr, text="test utterance", prev_turn_text="")
    assert np.isfinite(pros.f0_terminal_slope_st_s)
    assert np.isfinite(pros.f0_end_to_median_st)
    assert 0.0 <= pros.voicing_confidence <= 1.0

    guard = VaaniGuard()
    decision = guard.check_waveform(y, sr, text="test utterance")
    assert decision.action.value in ("PROCEED", "CONFIRM", "RETRY", "ESCALATE")
    assert 0.0 <= decision.risk_score <= 1.0
    assert decision.verification_scope == "acoustic_and_conversational_risk_only"
