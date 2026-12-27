"""Offline unit tests for Track B (Indic scorer, calibration, cache, autofix, triage)."""

from __future__ import annotations

from pathlib import Path

from vaanieval.autofix import extract_keyterm_fixes
from vaanieval.cache import APICache, make_cache_key
from vaanieval.calibrate import run_calibration
from vaanieval.schemas import ClipRecord, EvalResult, FailureBucket, TranscriptionResult
from vaanieval.score import normalize_indic, score_pair


def test_indic_normalizer_and_beyond_wer_scorer():
    assert normalize_indic("मुझे पाँच सौ रुपये") == normalize_indic("मुझे 500 inr")
    assert normalize_indic("बॅलन्स(balance)") == ["बॅलन्स"]

    # Harmless numeral drift should NOT fail
    ok = score_pair("मुझे पाँच सौ रुपये चाहिए", "मुझे 500 रुपये चाहिए")
    assert ok["is_failure"] is False
    assert ok["fair_wer"] == 0.0

    # Sneaky negation flip MUST fail even though vanilla WER is low!
    neg = score_pair("please mera current order cancel mat karo", "please mera current order cancel karo")
    assert neg["negation_mismatch"] is True
    assert neg["is_failure"] is True
    assert neg["deceptive_pass"] is True

    # Prosody '?' vs '.' flip MUST fail!
    pros = score_pair("refund approved?", "refund approved.", is_question_ref=True, is_question_hyp=False)
    assert pros["prosody_flip"] is True
    assert pros["failure_bucket"] == FailureBucket.PROSODY_FLIP

    # Silent API error -> SYSTEM_FAULT
    fault = score_pair("hello world", "", error_type="HTTP_429")
    assert fault["failure_bucket"] == FailureBucket.SYSTEM_FAULT and fault["is_failure"] is True


def test_calibration_beats_vanilla_wer():
    rep = run_calibration("suites/calibration_controls.yaml")
    assert rep["n_controls"] >= 40
    assert rep["auc_vaanieval"] > rep["auc_vanilla_wer"] + 0.10
    assert rep["kappa_vaanieval"] > rep["kappa_vanilla_wer"]


def test_sqlite_cache_roundtrip(tmp_path: Path):
    cache = APICache(tmp_path / "cache.sqlite3")
    key = make_cache_key("sarvam", "saaras:v4", {"lang": "hi-IN"}, "abc123")
    assert cache.get(key) is None
    cache.set(key, "sarvam", "saaras:v4", {"text": "नमस्ते"}, estimated_credits=0.05)
    hit = cache.get(key)
    assert hit == {"text": "नमस्ते"}
    st = cache.stats()
    assert st["entries"] == 1 and st["session_hits"] == 1 and st["session_misses"] == 1
    cache.close()


def test_autofix_caps_at_50_keyterms():
    clips = [
        EvalResult(
            clip=ClipRecord(
                id=f"c{i}",
                source_dataset="dianavdavidson/MUCS-Hinglish",
                group_id="g1",
                reference_text="nested loop",
                english_words=[f"term{i}_{j}" for j in range(5)],
                cohort_tag="hinglish_codemix",
            ),
            transcription=TranscriptionResult(provider="sarvam", model="saaras:v4", text="wrong"),
            failure_bucket=FailureBucket.LINGUISTIC_DOMAIN_FAIL,
            is_failure=True,
        )
        for i in range(15)
    ]
    kts = extract_keyterm_fixes(clips, max_terms=50)
    assert len(kts) == 50
    assert kts[0].failure_hits >= 1
