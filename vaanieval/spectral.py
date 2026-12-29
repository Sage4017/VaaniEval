"""Analysis-only Fourier spectral diagnostics (ZERO synthetic noise generation).

Uses Welch's averaged Hann-windowed periodogram for consistent spectral variance,
P10-P15 noise-floor quantiles for blind SNR (no clean reference needed), and
local MAD z-score peak testing for 50/100/150 Hz Indian AC mains / fan hum.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np
import soundfile as sf
from scipy import signal

from vaanieval.schemas import SpectralFeatures

TARGET_SR = 16000
SPECTRAL_FEATURE_NAMES = [
    "snr_est_db",
    "low_freq_ratio",
    "phone_band_ratio",
    "high_freq_ratio",
    "spectral_centroid_hz",
    "spectral_bandwidth_hz",
    "spectral_flatness",
    "hum_50hz_zscore",
    "clipping_ratio",
    "zero_crossing_rate",
]


def load_audio_mono_16k(path: str | Path, target_sr: int = TARGET_SR) -> tuple[np.ndarray, int]:
    """Load any audio file (WAV/FLAC via soundfile; MP3/WebM/M4A/OGG via ffmpeg fallback)."""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Audio file not found: {p}")

    try:
        y, sr = sf.read(str(p), dtype="float32", always_2d=False)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
    except Exception:
        ffmpeg = shutil.which("ffmpeg")
        if not ffmpeg:
            raise RuntimeError(f"Could not decode {p.name} and ffmpeg is not installed.")
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp_path = tmp.name
        try:
            proc = subprocess.run(
                [ffmpeg, "-y", "-i", str(p), "-ac", "1", "-ar", str(target_sr), "-f", "wav", tmp_path],
                capture_output=True,
                timeout=30,
            )
            if proc.returncode != 0:
                raise RuntimeError(f"ffmpeg failed decoding {p.name}: {proc.stderr.decode(errors='ignore')[:200]}")
            y, sr = sf.read(tmp_path, dtype="float32", always_2d=False)
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    y = np.asarray(y, dtype=np.float32)
    y = np.nan_to_num(y, nan=0.0, posinf=1.0, neginf=-1.0)
    if sr != target_sr and len(y) > 0:
        # Rational polyphase resampling preserves spectrum cleanly
        from math import gcd

        g = gcd(int(target_sr), int(sr))
        y = signal.resample_poly(y, int(target_sr) // g, int(sr) // g).astype(np.float32)
        sr = target_sr
    return y, int(sr)


def _estimate_blind_snr_db(y: np.ndarray, sr: int) -> float:
    """Proxy blind SNR estimate (dB) using P85 active-frame energy vs P15 noise-floor energy.

    WARNING: This is a heuristic estimate, NOT ground-truth SNR. It assumes at least
    ~15% pause/noise frames and can under-estimate SNR on continuous speech, tones, or music.
    Validate estimation error with `python scripts/validate_snr.py`.
    """
    frame_len = max(128, int(0.025 * sr))
    hop = max(64, int(0.010 * sr))
    if len(y) < frame_len * 2:
        rms = float(np.sqrt(np.mean(y ** 2) + 1e-12))
        return 0.0 if rms < 1e-5 else 15.0

    # Strided view (O(1) memory, ~10x faster than Python loop)
    y64 = np.asarray(y, dtype=np.float64)
    n_frames = 1 + (len(y64) - frame_len) // hop
    cs = np.empty(len(y64) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(y64 * y64, out=cs[1:])
    starts = np.arange(n_frames) * hop
    energies = (cs[starts + frame_len] - cs[starts]) / frame_len + 1e-12

    noise_floor = float(np.percentile(energies, 15))
    speech_level = float(np.percentile(energies, 85))
    snr = 10.0 * np.log10(max(speech_level, 1e-12) / max(noise_floor, 1e-12))
    return float(np.clip(snr, -5.0, 50.0))


def _hum_mad_zscore(freqs: np.ndarray, psd: np.ndarray) -> float:
    """Robust MAD z-score checking Indian 50 Hz mains hum & 100/150 Hz harmonics."""
    log_psd = 10.0 * np.log10(np.maximum(psd, 1e-18))
    best_z = 0.0
    for target_hz in (50.0, 100.0, 150.0):
        in_peak = np.abs(freqs - target_hz) <= 5.0
        # Stay clear of Hann main lobe while remaining local
        local_bg = (np.abs(freqs - target_hz) >= 14.0) & (np.abs(freqs - target_hz) <= 60.0)
        if not np.any(in_peak) or np.sum(local_bg) < 3:
            continue
        peak_db = float(np.max(log_psd[in_peak]))
        bg_vals = log_psd[local_bg]
        med = float(np.median(bg_vals))
        mad = float(np.median(np.abs(bg_vals - med)))
        sigma = max(1.4826 * mad, 1.5)
        z = (peak_db - med) / sigma
        if z > best_z:
            best_z = z
    return float(np.clip(best_z, 0.0, 30.0))


def _estimate_tail_cutoff_ratio(y: np.ndarray, sr: int, rms_db: float) -> float:
    """Detect mid-word telephony VAD cutoff: final 80ms RMS vs active speech P85 RMS."""
    if sr <= 0 or len(y) < int(0.40 * sr) or rms_db < -40.0:
        return 0.0
    frame_len = max(128, int(0.025 * sr))
    hop = max(64, int(0.010 * sr))
    y64 = np.asarray(y, dtype=np.float64)
    n_frames = 1 + (len(y64) - frame_len) // hop
    if n_frames < 5:
        return 0.0
    cs = np.empty(len(y64) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(y64 * y64, out=cs[1:])
    starts = np.arange(n_frames) * hop
    frame_rms = np.sqrt((cs[starts + frame_len] - cs[starts]) / frame_len + 1e-12)
    speech_p85 = float(np.percentile(frame_rms, 85))
    if speech_p85 < 1e-4:
        return 0.0
    tail_n = max(1, int(0.080 * sr))
    tail_rms = float(np.sqrt(np.mean(y64[-tail_n:] ** 2) + 1e-12))
    return float(np.clip(tail_rms / speech_p85, 0.0, 2.0))


def analyze_spectral(y: np.ndarray, sr: int = TARGET_SR) -> SpectralFeatures:
    """Compute 10+ deterministic Fourier acoustic features for one audio waveform."""
    y = np.asarray(y, dtype=np.float64)
    duration_s = float(len(y) / sr) if sr > 0 else 0.0
    if len(y) == 0:
        return SpectralFeatures(
            duration_s=0.0,
            sample_rate=sr,
            rms_db=-90.0,
            snr_est_db=0.0,
            low_freq_ratio=0.0,
            phone_band_ratio=0.0,
            high_freq_ratio=0.0,
            spectral_centroid_hz=0.0,
            spectral_bandwidth_hz=0.0,
            spectral_flatness=0.0,
            hum_50hz_zscore=0.0,
            clipping_ratio=0.0,
            zero_crossing_rate=0.0,
        )

    y = y - float(np.mean(y))  # remove DC offset before FFT
    rms = float(np.sqrt(np.mean(y ** 2) + 1e-18))
    rms_db = float(np.clip(20.0 * np.log10(max(rms, 1e-9)), -90.0, 0.0))
    clipping_ratio = float(np.mean(np.abs(y) >= 0.98))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(y)))) if len(y) > 1 else 0.0)

    # High-resolution Welch PSD (~3.9 Hz bin at 16 kHz / 4096 FFT) for accurate 50 Hz hum check
    nperseg = min(len(y), 4096)
    if nperseg < 64:
        nperseg = len(y)
    freqs, psd = signal.welch(
        y,
        fs=sr,
        window="hann",
        nperseg=nperseg,
        noverlap=nperseg // 2,
        scaling="density",
    )
    psd = np.maximum(psd, 1e-18)
    df = float(freqs[1] - freqs[0]) if len(freqs) > 1 else 1.0
    total_e = float(np.sum(psd) * df) + 1e-18

    low_mask = freqs < 300.0
    phone_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    high_mask = freqs > 3400.0

    low_ratio = float(np.sum(psd[low_mask]) * df / total_e)
    phone_ratio = float(np.sum(psd[phone_mask]) * df / total_e)
    high_ratio = float(np.sum(psd[high_mask]) * df / total_e)

    # Weighted spectral centroid & bandwidth
    w = psd / np.sum(psd)
    centroid = float(np.sum(freqs * w))
    bandwidth = float(np.sqrt(np.maximum(0.0, np.sum(((freqs - centroid) ** 2) * w))))

    # Spectral flatness (Wiener entropy: geometric mean / arithmetic mean)
    speech_psd = psd[freqs >= 50.0] if np.any(freqs >= 50.0) else psd
    geo_mean = float(np.exp(np.mean(np.log(speech_psd))))
    arith_mean = float(np.mean(speech_psd))
    flatness = float(np.clip(geo_mean / max(arith_mean, 1e-18), 0.0, 1.0))

    snr_db = _estimate_blind_snr_db(y, sr)
    hum_z = _hum_mad_zscore(freqs, psd)
    tail_cutoff = _estimate_tail_cutoff_ratio(y, sr, rms_db)

    return SpectralFeatures(
        duration_s=round(duration_s, 3),
        sample_rate=sr,
        rms_db=round(rms_db, 2),
        snr_est_db=round(snr_db, 2),
        low_freq_ratio=round(low_ratio, 4),
        phone_band_ratio=round(phone_ratio, 4),
        high_freq_ratio=round(high_ratio, 4),
        spectral_centroid_hz=round(centroid, 1),
        spectral_bandwidth_hz=round(bandwidth, 1),
        spectral_flatness=round(flatness, 4),
        hum_50hz_zscore=round(hum_z, 2),
        clipping_ratio=round(clipping_ratio, 5),
        zero_crossing_rate=round(zcr, 4),
        tail_cutoff_ratio=round(tail_cutoff, 3),
    )


def features_to_vector(f: SpectralFeatures) -> np.ndarray:
    """Return deterministic 10-d feature vector matching SPECTRAL_FEATURE_NAMES."""
    return np.asarray([float(getattr(f, name)) for name in SPECTRAL_FEATURE_NAMES], dtype=np.float64)


def extract_psd_curve(y: np.ndarray, sr: int = TARGET_SR, n_points: int = 80) -> tuple[list[float], list[float]]:
    """Compact Welch PSD curve (Hz, dB) for interactive frontend plots."""
    if len(y) < 32:
        return ([], [])
    nperseg = min(len(y), 1024)
    freqs, psd = signal.welch(np.asarray(y, dtype=np.float64), fs=sr, window="hann", nperseg=nperseg)
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-14))
    max_hz = min(sr / 2.0, 8000.0)
    mask = (freqs >= 30.0) & (freqs <= max_hz)
    f_sub = freqs[mask]
    p_sub = psd_db[mask]
    if len(f_sub) <= n_points:
        return ([round(float(x), 1) for x in f_sub], [round(float(x), 2) for x in p_sub])
    idx = np.linspace(0, len(f_sub) - 1, n_points).astype(int)
    return ([round(float(f_sub[i]), 1) for i in idx], [round(float(p_sub[i]), 2) for i in idx])


def render_spectrogram_png(
    y: np.ndarray,
    sr: int,
    out_path: str | Path,
    features: Optional[SpectralFeatures] = None,
    title: str = "",
) -> Path:
    """Render an editorial dark-slate STFT spectrogram + Welch PSD side panel."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(y_arr) < 128:
        y_arr = np.pad(y_arr, (0, 128 - len(y_arr)))

    nperseg = min(1024, max(64, len(y_arr) // 4))
    noverlap = int(nperseg * 0.75)
    f, t, zxx = signal.stft(y_arr, fs=sr, window="hann", nperseg=nperseg, noverlap=noverlap)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(zxx), 1e-7))
    vmax = float(np.percentile(mag_db, 99.5))
    vmin = max(vmax - 70.0, float(np.percentile(mag_db, 10)))

    fig = plt.figure(figsize=(8.6, 3.1), facecolor="#0B0D12", dpi=130)
    gs = fig.add_gridspec(1, 2, width_ratios=[3.6, 1.2], wspace=0.06, left=0.08, right=0.98, top=0.84, bottom=0.18)

    ax = fig.add_subplot(gs[0])
    ax.set_facecolor("#0B0D12")
    ax.pcolormesh(t, f / 1000.0, mag_db, shading="gouraud", cmap="magma", vmin=vmin, vmax=vmax)
    ax.set_ylim(0, min(8.0, sr / 2000.0))
    ax.axhline(0.3, color="#38BDF8", lw=0.8, ls="--", alpha=0.65)
    ax.axhline(3.4, color="#38BDF8", lw=0.8, ls="--", alpha=0.65)
    ax.text(0.015, 3.55, "3.4 kHz consonant band", color="#7DD3FC", fontsize=6.5, transform=ax.get_yaxis_transform())
    ax.set_xlabel("Time (s)", color="#94A3B8", fontsize=8)
    ax.set_ylabel("Frequency (kHz)", color="#94A3B8", fontsize=8)
    ax.tick_params(colors="#64748B", labelsize=7)
    for sp in ax.spines.values():
        sp.set_color("#1E222B")

    ax2 = fig.add_subplot(gs[1], sharey=ax)
    ax2.set_facecolor("#0B0D12")
    fp, psd = signal.welch(y_arr, fs=sr, window="hann", nperseg=min(len(y_arr), 1024))
    psd_db = 10.0 * np.log10(np.maximum(psd, 1e-14))
    ax2.plot(psd_db, fp / 1000.0, color="#60A5FA", lw=1.15)
    ax2.fill_betweenx(fp / 1000.0, np.min(psd_db), psd_db, color="#3B82F6", alpha=0.18)
    ax2.axhline(0.3, color="#38BDF8", lw=0.7, ls="--", alpha=0.5)
    ax2.axhline(3.4, color="#38BDF8", lw=0.7, ls="--", alpha=0.5)
    if features and features.hum_50hz_zscore >= 4.0:
        ax2.axhline(0.05, color="#F59E0B", lw=1.1, alpha=0.9)
        ax2.text(0.06, 0.25, f"50 Hz hum z={features.hum_50hz_zscore:.1f}", color="#FBBF24", fontsize=6.2, transform=ax2.get_yaxis_transform())
    ax2.set_xlabel("Welch PSD (dB)", color="#94A3B8", fontsize=8)
    ax2.tick_params(axis="x", colors="#64748B", labelsize=7)
    ax2.tick_params(axis="y", left=False, labelleft=False)
    for sp in ax2.spines.values():
        sp.set_color("#1E222B")

    header = title or "STFT Spectrogram & Welch PSD"
    if features:
        header += f"   |   SNR ~{features.snr_est_db:.1f} dB  ·  >3.4 kHz {features.high_freq_ratio*100:.1f}%  ·  Hum z={features.hum_50hz_zscore:.1f}"
    fig.text(0.08, 0.91, header, color="#E2E8F0", fontsize=8.5, fontweight="medium")
    fig.savefig(str(out), facecolor="#0B0D12")
    plt.close(fig)
    return out
