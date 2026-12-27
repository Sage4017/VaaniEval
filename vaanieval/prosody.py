"""Speaker-normalized Fourier F0 pitch contour + prev_turn context cues.

Solves the identical-word-order question/statement problem in Indian speech
(e.g. 'refund approved.' vs 'refund approved?', 'order cancel kar diya.' vs '?').
Runs FFT-based autocorrelation only over voiced frames (fast on CPU: < 5 ms).
"""

from __future__ import annotations

import re

import numpy as np

from vaanieval.schemas import ProsodyFeatures

# Bilingual Hindi / Marathi / Hinglish / English question & WH markers
Q_MARKERS = {
    # English
    "what", "when", "where", "why", "how", "who", "whom", "which", "whose",
    "is", "are", "was", "were", "do", "does", "did", "can", "could", "will", "would", "should", "have", "has",
    # Hinglish / Romanized Hindi & Marathi
    "kya", "kyu", "kyun", "kab", "kahan", "kaha", "kaise", "kaisa", "kaisi", "kaun", "kitna", "kitne", "kitni",
    "kay", "kadhi", "kuthe", "kasa", "kashi", "kon", "kiti", "ka", "na",
    # Devanagari Hindi / Marathi
    "क्या", "क्यों", "कब", "कहाँ", "कहा", "कैसे", "कैसा", "कैसी", "कौन", "कितना", "कितने", "कितनी",
    "काय", "कधी", "कुठे", "कसा", "कशी", "कोण", "किती", "का",
}

STOPWORDS = {
    "the", "a", "an", "to", "of", "in", "on", "for", "and", "or", "is", "are", "it", "this", "that",
    "है", "हैं", "था", "थी", "थे", "का", "की", "के", "में", "से", "को", "और", "तो", "भी", "ने", "पर",
    "आहे", "आहेत", "होता", "होती", "चे", "ची", "चा", "मध्ये", "आणि", "पण", "तर", "ला",
    "hai", "hain", "ka", "ki", "ke", "mein", "se", "ko", "aur", "toh", "bhi", "aahe", "aani", "pan",
}

_TOKEN_RE = re.compile(r"[\w\u0900-\u097F]+", re.UNICODE)


def _tokenize(text: str) -> list[str]:
    return [t.lower() for t in _TOKEN_RE.findall(text or "")]


def _fft_autocorr_f0(frame: np.ndarray, sr: int, fmin: float = 65.0, fmax: float = 420.0) -> tuple[float, float]:
    """Return (f0_hz, voicing_strength) via zero-padded FFT autocorrelation."""
    n = len(frame)
    if n < 64:
        return (0.0, 0.0)
    x = frame.astype(np.float64) - float(np.mean(frame))
    energy = float(np.sum(x * x))
    if energy < 1e-8:
        return (0.0, 0.0)
    win = np.hanning(n)
    xw = x * win
    n_fft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(xw, n=n_fft)
    ac = np.fft.irfft(spec * np.conj(spec), n=n_fft)[:n]
    if ac[0] <= 1e-12:
        return (0.0, 0.0)
    ac_norm = ac / ac[0]

    lag_min = max(1, int(sr / fmax))
    lag_max = min(n - 2, int(sr / fmin))
    if lag_max <= lag_min:
        return (0.0, 0.0)
    region = ac_norm[lag_min:lag_max]
    peak_rel = int(np.argmax(region))
    lag = lag_min + peak_rel
    strength = float(region[peak_rel])

    # Parabolic interpolation around peak lag for sub-sample precision
    if 1 <= lag < n - 1:
        y0, y1, y2 = float(ac_norm[lag - 1]), float(ac_norm[lag]), float(ac_norm[lag + 1])
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-9:
            delta = 0.5 * (y0 - y2) / denom
            lag = max(1.0, lag + float(np.clip(delta, -0.5, 0.5)))

    f0 = float(sr / lag) if lag > 0 else 0.0
    if not (fmin <= f0 <= fmax):
        return (0.0, 0.0)
    return (f0, float(np.clip(strength, 0.0, 1.0)))


def extract_context_features(text: str, prev_turn_text: str = "", allow_punctuation: bool = False) -> dict[str, float | bool]:
    """Extract lightweight bilingual question-marker & prev_turn echo cues.

    NOTE: allow_punctuation MUST stay False during '?' vs '.' training/ablation
    so the literal '?' character never leaks the target label into text_only!
    """
    toks = _tokenize(text)
    has_q_marker = bool(any(t in Q_MARKERS for t in toks[:4]))
    if allow_punctuation and ("?" in (text or "")):
        has_q_marker = True
    # Sentence-final Hindi/Marathi polar particles ('kya', 'na', 'ka', 'क्या', 'ना', 'का')
    if toks and toks[-1] in {"kya", "na", "ka", "क्या", "ना", "का", "right"}:
        has_q_marker = True

    prev = (prev_turn_text or "").strip()
    prev_was_q = "?" in prev or any(t in Q_MARKERS for t in _tokenize(prev)[:3])

    cur_content = {t for t in toks if len(t) > 1 and t not in STOPWORDS}
    prev_content = {t for t in _tokenize(prev) if len(t) > 1 and t not in STOPWORDS}
    if cur_content and prev_content:
        echo = len(cur_content & prev_content) / min(len(cur_content), len(prev_content))
    else:
        echo = 0.0

    return {
        "has_q_marker": bool(has_q_marker),
        "prev_turn_echo_overlap": round(float(np.clip(echo, 0.0, 1.0)), 4),
        "prev_turn_was_question": bool(prev_was_q),
    }


def extract_prosody_features(
    y: np.ndarray,
    sr: int,
    text: str = "",
    prev_turn_text: str = "",
    tail_seconds: float = 1.0,
) -> ProsodyFeatures:
    """Compute speaker-normalized semitone F0 slope/offset over final phrase + prev_turn cues."""
    ctx = extract_context_features(text, prev_turn_text)
    y_arr = np.asarray(y, dtype=np.float64)
    if len(y_arr) < int(0.15 * sr):
        return ProsodyFeatures(
            speaker_median_f0_hz=0.0,
            f0_terminal_slope_st_s=0.0,
            f0_end_to_median_st=0.0,
            tail_energy_slope_db_s=0.0,
            voicing_confidence=0.0,
            has_q_marker=bool(ctx["has_q_marker"]),
            prev_turn_echo_overlap=float(ctx["prev_turn_echo_overlap"]),
            prev_turn_was_question=bool(ctx["prev_turn_was_question"]),
        )

    frame_len = max(256, int(0.040 * sr))  # 40ms covers >= 2.6 periods at 65 Hz
    hop = max(128, int(0.015 * sr))
    n_frames = max(0, 1 + (len(y_arr) - frame_len) // hop)

    # Sample up to ~6s evenly for speaker median F0 baseline (keeps CPU < 5ms on long clips)
    max_baseline_frames = 140
    stride = max(1, n_frames // max_baseline_frames) if n_frames > max_baseline_frames else 1

    baseline_f0 = []
    rms_all = []
    for i in range(0, n_frames, stride):
        seg = y_arr[i * hop : i * hop + frame_len]
        rms_all.append(float(np.sqrt(np.mean(seg ** 2) + 1e-12)))
    energy_thr = max(float(np.percentile(rms_all, 35)) * 0.6, 1e-4) if rms_all else 1e-4

    for i in range(0, n_frames, stride):
        seg = y_arr[i * hop : i * hop + frame_len]
        if float(np.sqrt(np.mean(seg ** 2) + 1e-12)) < energy_thr:
            continue
        f0, strength = _fft_autocorr_f0(seg, sr)
        if f0 > 0.0 and strength >= 0.38:
            baseline_f0.append(f0)

    median_f0 = float(np.median(baseline_f0)) if baseline_f0 else 0.0

    # High-resolution final phrase window
    tail_samples = min(len(y_arr), int(tail_seconds * sr))
    y_tail = y_arr[-tail_samples:]
    n_tail = max(0, 1 + (len(y_tail) - frame_len) // hop)

    voiced_t: list[float] = []
    voiced_st: list[float] = []
    voiced_str: list[float] = []
    energy_t: list[float] = []
    energy_db: list[float] = []

    for i in range(n_tail):
        seg = y_tail[i * hop : i * hop + frame_len]
        t_s = float((i * hop + frame_len * 0.5) / sr)
        rms = float(np.sqrt(np.mean(seg ** 2) + 1e-12))
        energy_t.append(t_s)
        energy_db.append(float(np.clip(20.0 * np.log10(max(rms, 1e-8)), -80.0, 0.0)))
        if rms < energy_thr:
            continue
        f0, strength = _fft_autocorr_f0(seg, sr)
        if f0 > 0.0 and strength >= 0.35 and median_f0 > 0.0:
            st = float(12.0 * np.log2(f0 / median_f0))
            st = float(np.clip(st, -14.0, 14.0))
            voiced_t.append(t_s)
            voiced_st.append(st)
            voiced_str.append(strength)

    voicing_conf = 0.0
    if n_tail > 0 and voiced_str:
        voicing_conf = float(np.clip((len(voiced_t) / max(n_tail, 1)) * 1.4 * float(np.mean(voiced_str)), 0.0, 1.0))

    # Median-filter single octave jumps before slope regression
    if len(voiced_st) >= 3:
        st_arr = np.asarray(voiced_st, dtype=np.float64)
        smooth = np.copy(st_arr)
        for k in range(1, len(st_arr) - 1):
            smooth[k] = float(np.median(st_arr[k - 1 : k + 2]))
        t_arr = np.asarray(voiced_t, dtype=np.float64)
        # Slope over final voiced sub-window (last ~0.55s)
        sub_mask = t_arr >= (t_arr[-1] - 0.55)
        if np.sum(sub_mask) >= 3 and (t_arr[sub_mask][-1] - t_arr[sub_mask][0]) > 0.04:
            slope = float(np.polyfit(t_arr[sub_mask], smooth[sub_mask], 1)[0])
        elif (t_arr[-1] - t_arr[0]) > 0.04:
            slope = float(np.polyfit(t_arr, smooth, 1)[0])
        else:
            slope = 0.0
        slope = float(np.clip(slope, -40.0, 40.0))
        end_offset = float(np.mean(smooth[-min(4, len(smooth)) :]))
        contour_st = [round(float(x), 2) for x in smooth]
        contour_t = [round(float(x), 3) for x in t_arr]
    else:
        slope = 0.0
        end_offset = 0.0
        contour_st = [round(float(x), 2) for x in voiced_st]
        contour_t = [round(float(x), 3) for x in voiced_t]

    if len(energy_t) >= 3 and (energy_t[-1] - energy_t[0]) > 0.05:
        e_slope = float(np.clip(np.polyfit(np.asarray(energy_t), np.asarray(energy_db), 1)[0], -60.0, 60.0))
    else:
        e_slope = 0.0

    return ProsodyFeatures(
        speaker_median_f0_hz=round(median_f0, 1),
        f0_terminal_slope_st_s=round(slope, 2),
        f0_end_to_median_st=round(end_offset, 2),
        tail_energy_slope_db_s=round(e_slope, 2),
        voicing_confidence=round(voicing_conf, 3),
        f0_contour_st=contour_st,
        f0_times_s=contour_t,
        has_q_marker=bool(ctx["has_q_marker"]),
        prev_turn_echo_overlap=float(ctx["prev_turn_echo_overlap"]),
        prev_turn_was_question=bool(ctx["prev_turn_was_question"]),
    )


def heuristic_question_prob(p: ProsodyFeatures) -> float:
    """Fast calibrated fallback combining speaker-normalized F0 + prev_turn context."""
    logit = -1.25
    # Acoustic rising terminal pitch (weighted by voicing confidence!)
    logit += p.voicing_confidence * (0.14 * p.f0_terminal_slope_st_s + 0.18 * p.f0_end_to_median_st)
    # Context cues resolve falling WH-questions & echo confirmations
    if p.has_q_marker:
        logit += 1.65
    if p.prev_turn_echo_overlap >= 0.45 and p.f0_terminal_slope_st_s > -1.0:
        logit += 0.85
    if p.prev_turn_was_question and not p.has_q_marker:
        logit -= 0.70
    return float(1.0 / (1.0 + np.exp(-np.clip(logit, -8.0, 8.0))))
