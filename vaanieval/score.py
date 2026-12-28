"""Beyond-WER Indic scorer & 5-bucket Failure Triage classifier.

Fixes BOTH failure directions of plain WER:
- False positives: harmless script/spelling/numeral/inline-gloss drift (e.g. 'पाँच सौ' vs '500')
- False negatives: meaning-breaking negation flips, domain terms, numeric/unit errors, '?' vs '.' flips, silent API drops.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Optional

from vaanieval.schemas import ClipRecord, EvalResult, FailureBucket, ProsodyFeatures, SpectralFeatures, TranscriptionResult

_DEV_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")
# Preserve Latin word chars + all major Indic Unicode blocks (Devanagari..Malayalam)
_PUNCT_RE = re.compile(r"[^\w\s\u0900-\u0D7F]", re.UNICODE)
_WS_RE = re.compile(r"\s+")
_INLINE_GLOSS_RE = re.compile(r"\(([A-Za-z0-9\s\-]+)\)")

# Use Unicode-safe space/punctuation boundaries (Python \b breaks on Devanagari matras!)
_B_L = r"(?:^|(?<=[\s,।?!.\-]))"
_B_R = r"(?=$|[\s,।?!.\-])"

_SPOKEN_EXACT_REPLACEMENTS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(rf"{_B_L}(dedh\s+lakh|डेढ़\s+लाख|डेढ\s+लाख){_B_R}", re.I), "150000"),
    (re.compile(rf"{_B_L}(dhai\s+lakh|ढाई\s+लाख){_B_R}", re.I), "250000"),
    (re.compile(rf"{_B_L}(sava\s+lakh|सवा\s+लाख){_B_R}", re.I), "125000"),
    (re.compile(rf"{_B_L}(dedh\s+hazaar|dedh\s+hazar|डेढ़\s+हजार|डेढ़\s+हज़ार){_B_R}", re.I), "1500"),
    (re.compile(rf"{_B_L}(dhai\s+hazaar|dhai\s+hazar|ढाई\s+हजार|ढाई\s+हज़ार){_B_R}", re.I), "2500"),
    (re.compile(rf"{_B_L}(sava\s+hazaar|sava\s+hazar|सवा\s+हजार){_B_R}", re.I), "1250"),
    (re.compile(rf"{_B_L}(dedh\s+sau|डेढ़\s+सौ){_B_R}", re.I), "150"),
    (re.compile(rf"{_B_L}(dhai\s+sau|ढाई\s+सौ){_B_R}", re.I), "250"),
    (re.compile(rf"{_B_L}(sava\s+sau|सवा\s+सौ){_B_R}", re.I), "125"),
    (re.compile(rf"{_B_L}(paanch\s+sau|panch\s+sau|पाँच\s+सौ|पांच\s+सौ|five\s+hundred){_B_R}", re.I), "500"),
    (re.compile(rf"{_B_L}(ek\s+hazaar|ek\s+hazar|एक\s+हजार|एक\s+हज़ार|one\s+thousand){_B_R}", re.I), "1000"),
    (re.compile(rf"{_B_L}(do\s+sau|दो\s+सौ|two\s+hundred){_B_R}", re.I), "200"),
    (re.compile(rf"{_B_L}(ek\s+sau|एक\s+सौ|one\s+hundred){_B_R}", re.I), "100"),
    (re.compile(rf"{_B_L}(sau|सौ){_B_R}", re.I), "100"),
    (re.compile(rf"{_B_L}(saade\s+nau|साढ़े\s+नौ){_B_R}", re.I), "9:30"),
    (re.compile(rf"{_B_L}(saade\s+das|साढ़े\s+दस){_B_R}", re.I), "10:30"),
    (re.compile(rf"{_B_L}(haan\s+ji|han\s+ji|haanji|हाँ\s+जी){_B_R}", re.I), "haanji"),
    (re.compile(rf"{_B_L}(rs\.?|rupees|rupaye|रुपये|रुपए|₹){_B_R}", re.I), "inr"),
]

_WORD_DIGITS = {
    "zero": "0", "shunya": "0", "शून्य": "0",
    "ek": "1", "एक": "1", "one": "1",
    "do": "2", "दो": "2", "two": "2",
    "teen": "3", "तीन": "3", "three": "3",
    "char": "4", "chaar": "4", "चार": "4", "four": "4",
    "paanch": "5", "panch": "5", "पांच": "5", "पाँच": "5", "five": "5",
    "chhe": "6", "chhah": "6", "छह": "6", "six": "6",
    "saat": "7", "सात": "7", "seven": "7",
    "aath": "8", "आठ": "8", "eight": "8",
    "nau": "9", "नौ": "9", "nine": "9",
    "das": "10", "दस": "10", "ten": "10",
    "gyarah": "11", "ग्यारह": "11", "eleven": "11",
    "barah": "12", "बारह": "12", "twelve": "12",
    "terah": "13", "तेरह": "13", "thirteen": "13",
    "chaudah": "14", "चौदह": "14", "fourteen": "14",
    "pandrah": "15", "पंद्रह": "15", "पन्द्रह": "15", "fifteen": "15",
    "solah": "16", "सोलह": "16", "sixteen": "16",
    "satrah": "17", "सत्रह": "17", "seventeen": "17",
    "atharah": "18", "अठारह": "18", "अट्ठारह": "18", "eighteen": "18",
    "unnis": "19", "उन्नीस": "19", "nineteen": "19",
    "bees": "20", "बीस": "20", "twenty": "20",
    "tees": "30", "तीस": "30", "thirty": "30",
    "chalis": "40", "चालीस": "40", "forty": "40",
    "pachas": "50", "पचास": "50", "fifty": "50",
    "saath": "60", "साठ": "60", "sixty": "60",
    "sattar": "70", "सत्तर": "70", "seventy": "70",
    "assi": "80", "अस्सी": "80", "eighty": "80",
    "nabbe": "90", "नब्बे": "90", "ninety": "90",
}

_NEGATION_TOKENS = {
    # English
    "not", "no", "never", "dont", "don't", "cannot", "cant", "can't", "without", "stop", "avoid",
    # Hindi / Hinglish / Marathi
    "nahi", "nahin", "nai", "mat", "na", "bina", "nako", "naka", "naahi",
    "नहीं", "नहि", "मत", "ना", "बिना", "नाही", "नको", "नका", "नसतो", "नसते", "नसेल",
    # Tamil (script + Roman)
    "இல்லை", "வேண்டாம்", "இல்ல", "வேண்டா", "illai", "vendam", "vendaam",
    # Telugu (script + Roman)
    "కాదు", "వద్దు", "లేదు", "kadhu", "kaadu", "vaddu", "ledu",
    # Kannada (script + Roman)
    "ಇಲ್ಲ", "ಬೇಡ", "ಅಲ್ಲ", "illa", "beda",
    # Bengali
    "নয়", "নাই", "নি",
    # Gujarati (script + Roman)
    "નહીં", "ના", "નથી", "nathi",
    # Punjabi (Gurmukhi)
    "ਨਹੀਂ", "ਨਾ",
}

_UNIT_MAP = {
    "kg": "kg", "kilo": "kg", "kilogram": "kg", "किलो": "kg",
    "g": "g", "gm": "g", "gram": "g", "ग्राम": "g",
    "ml": "ml", "एमएल": "ml", "l": "l", "ltr": "l", "liter": "l", "litre": "l", "लीटर": "l",
}


def strip_inline_gloss(text: str) -> str:
    """Indic-DiarBench annotates loanwords as 'बॅलन्स(balance)' -> clean spoken token."""
    return _INLINE_GLOSS_RE.sub("", text or "")


def normalize_vanilla(text: str) -> list[str]:
    """Minimal normalization used to show where vanilla WER fails."""
    clean = strip_inline_gloss(text).lower().strip()
    clean = _PUNCT_RE.sub(" ", clean)
    clean = _WS_RE.sub(" ", clean).strip()
    return clean.split(" ") if clean else []


def normalize_indic(text: str) -> list[str]:
    """Fair Indic normalizer: Unicode NFC, ZWJ strip, Devanagari digits, spoken numbers, nukta."""
    s = unicodedata.normalize("NFC", strip_inline_gloss(text))
    s = s.replace("\u200d", "").replace("\u200c", "")
    # Remove common nukta combining mark (U+093C) so ज़/ज and क़/क match fairly
    s = s.replace("\u093c", "")
    s = s.translate(_DEV_DIGITS).lower()
    # Unify rupee comma formatting like 1,50,000 -> 150000
    s = re.sub(r"(\d),(\d)", r"\1\2", s)
    s = re.sub(r"(\d),(\d)", r"\1\2", s)
    for pat, repl in _SPOKEN_EXACT_REPLACEMENTS:
        s = pat.sub(f" {repl} ", s)
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    if not s:
        return []
    tokens = []
    for tok in s.split(" "):
        if tok in _WORD_DIGITS:
            tokens.append(_WORD_DIGITS[tok])
        elif tok in _UNIT_MAP:
            tokens.append(_UNIT_MAP[tok])
        else:
            tokens.append(tok)
    # Collapse consecutive single digits (e.g. ['5', '0', '2'] -> ['502']) for fair OTP/code scoring
    collapsed: list[str] = []
    i = 0
    while i < len(tokens):
        if len(tokens[i]) == 1 and tokens[i].isdigit():
            j = i
            buf = []
            while j < len(tokens) and len(tokens[j]) == 1 and tokens[j].isdigit():
                buf.append(tokens[j])
                j += 1
            if len(buf) >= 2:
                collapsed.append("".join(buf))
            else:
                collapsed.append(buf[0])
            i = j
        else:
            collapsed.append(tokens[i])
            i += 1
    return collapsed


def word_error_rate(ref_tokens: list[str], hyp_tokens: list[str]) -> float:
    """Exact Wagner-Fischer Levenshtein WER."""
    if not ref_tokens:
        return 0.0 if not hyp_tokens else 1.0
    m, n = len(ref_tokens), len(hyp_tokens)
    dp = list(range(n + 1))
    for i in range(1, m + 1):
        prev = dp[0]
        dp[0] = i
        rt = ref_tokens[i - 1]
        for j in range(1, n + 1):
            cur = dp[j]
            cost = 0 if rt == hyp_tokens[j - 1] else 1
            dp[j] = min(dp[j] + 1, dp[j - 1] + 1, prev + cost)
            prev = cur
    return float(dp[n] / m)


def extract_numbers(tokens: list[str]) -> list[str]:
    """Extract numeric tokens (e.g. amounts, dosages, IDs, times)."""
    return [t for t in tokens if any(c.isdigit() for c in t)]


def is_hallucination_loop(text: str) -> bool:
    """Detect ASR repetition loops (e.g. 'धन्यवाद धन्यवाद धन्यवाद' / 'thank you thank you thank you').

    Allows short conversational backchannels like 'जी जी जी' (<=2 chars repeated 3x) while
    catching 4+ repeats of short tokens or 3+ consecutive repeats of content words / 2-word phrases.
    """
    toks = normalize_indic(text)
    n = len(toks)
    if n < 3:
        return False
    # 1-word consecutive repeat
    run = 1
    for i in range(1, n):
        if toks[i] == toks[i - 1]:
            run += 1
            min_run = 3 if len(toks[i]) >= 4 else 4
            if run >= min_run:
                return True
        else:
            run = 1
    # 2-word consecutive bigram repeat (e.g. 'thank you thank you thank you')
    if n >= 6:
        for i in range(0, n - 5):
            pair = (toks[i], toks[i + 1])
            if (toks[i + 2], toks[i + 3]) == pair and (toks[i + 4], toks[i + 5]) == pair:
                return True
    return False


def has_negation(text: str) -> bool:
    """Detect negation/polarity markers strictly on whole-word boundaries (no Devanagari substring FPs)."""
    clean = unicodedata.normalize("NFC", strip_inline_gloss(text or ""))
    clean = clean.replace("\u200d", "").replace("\u200c", "").replace("\u093c", "")
    # Split on whitespace & punctuation while preserving Devanagari matras inside each word
    tokens = [tok.lower() for tok in re.split(r"[\s,।?!.\-\"'()]+", clean) if tok]
    if set(tokens) & _NEGATION_TOKENS:
        return True
    raw_toks = set(normalize_vanilla(text))
    return bool(raw_toks & _NEGATION_TOKENS)


def compute_token_diff(ref_text: str, hyp_text: str) -> list[dict[str, str]]:
    """Aligned token diff labeling harmless Indic variants vs real edits."""
    ref_t = normalize_indic(ref_text)
    hyp_t = normalize_indic(hyp_text)
    m, n = len(ref_t), len(hyp_t)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if ref_t[i - 1] == hyp_t[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    ops: list[dict[str, str]] = []
    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and ref_t[i - 1] == hyp_t[j - 1]:
            ops.append({"op": "eq", "ref": ref_t[i - 1], "hyp": hyp_t[j - 1]})
            i -= 1
            j -= 1
        elif i > 0 and j > 0 and dp[i][j] == dp[i - 1][j - 1] + 1:
            ops.append({"op": "sub", "ref": ref_t[i - 1], "hyp": hyp_t[j - 1]})
            i -= 1
            j -= 1
        elif i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            ops.append({"op": "del", "ref": ref_t[i - 1], "hyp": ""})
            i -= 1
        else:
            ops.append({"op": "ins", "ref": "", "hyp": hyp_t[j - 1]})
            j -= 1
    ops.reverse()
    return ops


def score_pair(
    ref_text: str,
    hyp_text: str,
    accepted_aliases: Optional[list[str]] = None,
    critical_entities: Optional[list[dict[str, str]]] = None,
    is_question_ref: Optional[bool] = None,
    is_question_hyp: Optional[bool] = None,
    error_type: Optional[str] = None,
    spectral: Optional[SpectralFeatures] = None,
    fair_wer_threshold: float = 0.25,
) -> dict[str, object]:
    """Full Beyond-WER grading + 5-bucket Failure Triage classification."""
    if error_type:
        return {
            "vanilla_wer": 1.0,
            "fair_wer": 1.0,
            "negation_mismatch": False,
            "entity_mismatch": False,
            "prosody_flip": False,
            "failure_bucket": FailureBucket.SYSTEM_FAULT,
            "is_failure": True,
            "deceptive_pass": False,
            "reasons": [f"API/system error ({error_type}) — must alert instead of silently dropping."],
            "recommended_fix": "Add retry w/ jitter on 429/5xx, hard alert on 402 quota exhaustion.",
        }

    ref_v = normalize_vanilla(ref_text)
    hyp_v = normalize_vanilla(hyp_text)
    vanilla_wer = word_error_rate(ref_v, hyp_v)

    ref_n = normalize_indic(ref_text)
    hyp_n = normalize_indic(hyp_text)
    fair_wer = word_error_rate(ref_n, hyp_n)
    if accepted_aliases:
        for alias in accepted_aliases:
            aw = word_error_rate(normalize_indic(alias), hyp_n)
            if aw < fair_wer:
                fair_wer = aw

    neg_ref = has_negation(ref_text)
    neg_hyp = has_negation(hyp_text)
    negation_mismatch = (neg_ref != neg_hyp)

    # Numeric/unit mismatch (general — dosages, amounts, times, IDs, dates)
    ref_nums = sorted(extract_numbers(ref_n))
    hyp_nums = sorted(extract_numbers(hyp_n))
    entity_mismatch = (ref_nums != hyp_nums) if ref_nums else False
    if critical_entities and not entity_mismatch:
        hyp_joined = " ".join(hyp_n)
        for ent in critical_entities:
            val = " ".join(normalize_indic(ent.get("canonical_value", "")))
            if val and val not in hyp_joined:
                entity_mismatch = True
                break

    if is_question_ref is None:
        is_question_ref = ("?" in (ref_text or ""))
    if is_question_hyp is None:
        is_question_hyp = ("?" in (hyp_text or ""))
    prosody_flip = bool(is_question_ref != is_question_hyp)

    hallucination_loop = is_hallucination_loop(hyp_text) and not is_hallucination_loop(ref_text)
    silence_hallucination = bool(spectral is not None and spectral.rms_db < -42.0 and len((hyp_text or "").strip()) >= 3)

    meaning_broken = (
        negation_mismatch
        or entity_mismatch
        or prosody_flip
        or hallucination_loop
        or silence_hallucination
        or (fair_wer > fair_wer_threshold)
    )
    deceptive_pass = bool(vanilla_wer <= 0.15 and meaning_broken)

    reasons: list[str] = []
    if negation_mismatch:
        reasons.append("Negation/polarity flipped (e.g. dropped 'mat'/'nahi'/'not').")
    if entity_mismatch:
        reasons.append(f"Number/entity mismatch: ref={ref_nums} vs hyp={hyp_nums}.")
    if prosody_flip:
        reasons.append(f"Question vs statement flip: ref={'?' if is_question_ref else '.'} vs hyp={'?' if is_question_hyp else '.'}.")
    if hallucination_loop:
        reasons.append("ASR hallucination repetition loop detected in transcript.")
    if silence_hallucination:
        reasons.append(f"Silence hallucination: ASR emitted text despite near-silent audio ({spectral.rms_db:.1f} dB).")
    if fair_wer > fair_wer_threshold:
        reasons.append(f"Fair WER {fair_wer*100:.0f}% exceeds {fair_wer_threshold*100:.0f}% threshold.")

    # 5-bucket triage classification
    if not meaning_broken:
        if vanilla_wer >= 0.20 and fair_wer <= 0.12:
            bucket = FailureBucket.HARMLESS_DRIFT
            reasons = [f"Harmless Indic drift: vanilla WER {vanilla_wer*100:.0f}% vs fair WER {fair_wer*100:.0f}%."]
            fix = "Safe to ignore — spelling/script/numeral difference only."
        else:
            bucket = FailureBucket.PASS
            fix = "No action needed — route via fast default path."
    elif prosody_flip and not entity_mismatch and not negation_mismatch and fair_wer <= fair_wer_threshold:
        bucket = FailureBucket.PROSODY_FLIP
        fix = "Enable VaaniGuard F0 + prev_turn confirmation before acting on ambiguous turns."
    elif silence_hallucination or (
        spectral is not None
        and (
            spectral.snr_est_db < 14.0
            or spectral.high_freq_ratio < 0.002
            or spectral.hum_50hz_zscore >= 4.0
            or spectral.clipping_ratio >= 0.005
            or spectral.tail_cutoff_ratio >= 0.90
        )
    ):
        bucket = FailureBucket.ACOUSTIC_FAIL
        if spectral is not None and spectral.snr_est_db < 14.0:
            reasons.append(f"Low blind SNR (~{spectral.snr_est_db:.1f} dB).")
        if spectral is not None and spectral.high_freq_ratio < 0.002:
            reasons.append(f"Heavily muffled high frequencies ({spectral.high_freq_ratio*100:.2f}% >3.4 kHz).")
        if spectral is not None and spectral.hum_50hz_zscore >= 4.0:
            reasons.append(f"50 Hz electrical/fan hum detected (z={spectral.hum_50hz_zscore:.1f}).")
        if spectral is not None and spectral.tail_cutoff_ratio >= 0.90:
            reasons.append(f"Mid-sentence VAD cutoff detected (tail/speech RMS ratio {spectral.tail_cutoff_ratio:.2f}).")
        fix = "Trigger VaaniGuard RETRY prompt (keyterms won't fix drowned-out acoustics or VAD cutoffs)."
    else:
        bucket = FailureBucket.LINGUISTIC_DOMAIN_FAIL
        fix = "Run Auto-Fix: add failing code-switch/domain terms to saaras:v4 keyterms."

    return {
        "vanilla_wer": round(vanilla_wer, 4),
        "fair_wer": round(fair_wer, 4),
        "negation_mismatch": bool(negation_mismatch),
        "entity_mismatch": bool(entity_mismatch),
        "prosody_flip": bool(prosody_flip),
        "failure_bucket": bucket,
        "is_failure": bool(meaning_broken),
        "deceptive_pass": deceptive_pass,
        "reasons": reasons,
        "recommended_fix": fix,
    }


def evaluate_result(
    clip: ClipRecord,
    transcription: TranscriptionResult,
    spectral: Optional[SpectralFeatures] = None,
    prosody: Optional[ProsodyFeatures] = None,
    predicted_question: Optional[bool] = None,
) -> EvalResult:
    """Attach full Beyond-WER scores & bucket triage onto an EvalResult."""
    hyp_text = transcription.text
    is_q_hyp = predicted_question if predicted_question is not None else ("?" in hyp_text)
    scored = score_pair(
        ref_text=clip.reference_text,
        hyp_text=hyp_text,
        accepted_aliases=clip.accepted_aliases,
        critical_entities=clip.critical_entities,
        is_question_ref=clip.is_question if clip.is_question is not None else ("?" in clip.reference_text),
        is_question_hyp=is_q_hyp,
        error_type=transcription.error_type,
        spectral=spectral,
    )
    return EvalResult(
        clip=clip,
        spectral=spectral,
        prosody=prosody,
        transcription=transcription,
        vanilla_wer=float(scored["vanilla_wer"]),
        fair_wer=float(scored["fair_wer"]),
        negation_mismatch=bool(scored["negation_mismatch"]),
        entity_mismatch=bool(scored["entity_mismatch"]),
        prosody_flip=bool(scored["prosody_flip"]),
        predicted_question=predicted_question,
        failure_bucket=scored["failure_bucket"],  # type: ignore[arg-type]
        is_failure=bool(scored["is_failure"]),
        deceptive_pass=bool(scored["deceptive_pass"]),
        reasons=list(scored["reasons"]),  # type: ignore[arg-type]
        recommended_fix=str(scored["recommended_fix"]),
    )
