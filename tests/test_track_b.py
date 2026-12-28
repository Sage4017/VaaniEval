"""Offline unit tests for Track B (Indic scorer, calibration, cache, autofix, triage)."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import yaml

from vaanieval.adapters.sarvam import SarvamClient
from vaanieval.autofix import extract_keyterm_fixes
from vaanieval.cache import APICache, make_cache_key
from vaanieval.calibrate import run_calibration
from vaanieval.runner import estimate_run_credits
from vaanieval.schemas import ClipRecord, EvalResult, FailureBucket, SpectralFeatures, TranscriptionResult
from vaanieval.score import normalize_indic, score_pair
from vaanieval.server import _safe_resolve_under
from vaanieval.triage import compute_triage_score, rank_calls_for_review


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


def test_triage_ranks_system_fault_and_deceptive_pass_first():
    clean = EvalResult(
        clip=ClipRecord(id="clean", source_dataset="ds", group_id="g1", reference_text="namaste"),
        failure_bucket=FailureBucket.PASS,
        is_failure=False,
        spectral=SpectralFeatures(
            duration_s=3.0,
            rms_db=-18.0,
            snr_est_db=32.0,
            low_freq_ratio=0.1,
            phone_band_ratio=0.8,
            high_freq_ratio=0.1,
            spectral_centroid_hz=1500.0,
            spectral_bandwidth_hz=900.0,
            spectral_flatness=0.05,
            hum_50hz_zscore=0.5,
            clipping_ratio=0.0,
            zero_crossing_rate=0.05,
        ),
    )
    deceptive = EvalResult(
        clip=ClipRecord(id="deceptive", source_dataset="ds", group_id="g1", reference_text="cancel mat karo"),
        failure_bucket=FailureBucket.LINGUISTIC_DOMAIN_FAIL,
        is_failure=True,
        deceptive_pass=True,
        question_prob=0.5,
    )
    fault = EvalResult(
        clip=ClipRecord(id="fault", source_dataset="ds", group_id="g1", reference_text="hello"),
        failure_bucket=FailureBucket.SYSTEM_FAULT,
        is_failure=True,
        disagreement_score=0.6,
    )
    assert compute_triage_score(fault) > compute_triage_score(deceptive) > compute_triage_score(clean)
    ranked = rank_calls_for_review([clean, deceptive, fault], top_n=2)
    assert [r.clip.id for r in ranked] == ["fault", "deceptive"]
    assert ranked[0].triage_score > 1.0


def test_fault_cases_yaml_all_flagged_system_fault():
    data = yaml.safe_load(Path("suites/fault_cases.yaml").read_text(encoding="utf-8"))
    cases = data["cases"]
    assert len(cases) >= 4
    for c in cases:
        res = score_pair(c["reference_text"], c["simulated_text"], error_type=c["simulated_error_type"])
        assert res["failure_bucket"].value == c["expected_bucket"]
        assert res["is_failure"] is c["expected_is_failure"]


def test_sarvam_client_retries_429_and_stops_on_402(tmp_path: Path):
    wav = tmp_path / "dummy.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 64)

    resp_429 = MagicMock(status_code=429, text="rate limited")
    resp_200 = MagicMock(status_code=200)
    resp_200.json.return_value = {"transcript": "नमस्ते", "language_code": "hi-IN", "request_id": "req-1"}

    client_mock = MagicMock()
    client_mock.__enter__.return_value = client_mock
    client_mock.post.side_effect = [resp_429, resp_200]

    with patch("vaanieval.adapters.sarvam.httpx.Client", return_value=client_mock), patch("vaanieval.adapters.sarvam.time.sleep"):
        sc = SarvamClient(api_key="test-key", max_retries=2)
        res = sc.speech_to_text(wav, language_code="hi-IN", mode="transcribe")
    assert res.http_status == 200
    assert res.text == "नमस्ते"
    assert res.error_type is None

    resp_402 = MagicMock(status_code=402, text="quota exhausted")
    client_402 = MagicMock()
    client_402.__enter__.return_value = client_402
    client_402.post.return_value = resp_402

    with patch("vaanieval.adapters.sarvam.httpx.Client", return_value=client_402):
        sc = SarvamClient(api_key="test-key", max_retries=3)
        res = sc.speech_to_text(wav, language_code="hi-IN", mode="transcribe")
    assert res.http_status == 402
    assert res.error_type == "QuotaExhausted_402"
    assert res.text == ""
    assert client_402.post.call_count == 1  # Hard stop, no wasted retries


def test_dry_run_credit_estimator():
    clips = [
        ClipRecord(id="c1", source_dataset="ds", group_id="g1", reference_text="a", start_time=0.0, end_time=10.0),
        ClipRecord(id="c2", source_dataset="ds", group_id="g1", reference_text="b", start_time=0.0, end_time=20.0),
    ]
    # 30s = 0.5 min * EST_CREDITS_PER_MIN_STT (0.49) = 0.245
    assert estimate_run_credits(clips) == 0.245


def test_server_path_traversal_guard(tmp_path: Path):
    safe_file = tmp_path / "ok.json"
    safe_file.write_text("{}", encoding="utf-8")
    assert _safe_resolve_under(tmp_path, "ok.json") == safe_file.resolve()
    assert _safe_resolve_under(tmp_path, "../secret.env") is None
    assert _safe_resolve_under(tmp_path, "sub/ok.json") is None
    assert _safe_resolve_under(tmp_path, "..\\secret.env") is None


def test_devanagari_negation_no_substring_false_positives_and_marathi_naka():
    from vaanieval.score import has_negation

    # Ordinary Hindi/Marathi words containing 'ना' or 'मत' substrings MUST NOT trigger negation
    for benign in ["खाना तैयार है", "नानी घर आईं", "आना जल्दी", "मतलब क्या है", "इसकी कीमत 500 है"]:
        assert has_negation(benign) is False, f"False negation positive on: {benign}"

    # Real Marathi 'नका' and Hindi 'मत'/'नहीं' MUST trigger negation
    assert has_negation("माझे पार्सल आज पाठवू नका") is True
    assert has_negation("order cancel mat karo") is True
    res = score_pair("माझे पार्सल आज पाठवू नका", "माझे पार्सल आज पाठवू")
    assert res["negation_mismatch"] is True
    assert res["is_failure"] is True


def test_autofix_mines_asr_diff_when_no_metadata_keyterms():
    r = EvalResult(
        clip=ClipRecord(
            id="custom_01",
            source_dataset="custom/phone_field",
            group_id="custom:spk1",
            reference_text="doctor ne raat ko Dolo 650 aur Crocin lene ko kaha",
        ),
        transcription=TranscriptionResult(
            provider="sarvam",
            model="saaras:v4",
            text="doctor ne raat ko Dolon 650 aur Crossing lene ko kaha",
        ),
        failure_bucket=FailureBucket.LINGUISTIC_DOMAIN_FAIL,
        is_failure=True,
    )
    kts = extract_keyterm_fixes([r], max_terms=10)
    terms = [k.term for k in kts]
    assert "dolo" in terms
    assert "crocin" in terms
    assert all(k.source == "asr_diff_miss" for k in kts)


def test_load_custom_clips_sidecar_and_metadata_posix(tmp_path: Path):
    import numpy as np
    import soundfile as sf
    from vaanieval.datasets_loader import load_custom_clips

    wav1 = tmp_path / "fan_call.wav"
    sf.write(str(wav1), np.zeros(8000, dtype=np.float32), 16000)
    (tmp_path / "fan_call.txt").write_text("refund approved?", encoding="utf-8")

    wav2 = tmp_path / "street_call.wav"
    sf.write(str(wav2), np.zeros(8000, dtype=np.float32), 16000)
    (tmp_path / "metadata.jsonl").write_text(
        '{"file": "street_call.wav", "reference_text": "cancel mat karo", "language": "hi-IN", "speaker_id": "rishi"}\n',
        encoding="utf-8",
    )

    recs = load_custom_clips(tmp_path)
    assert len(recs) == 2
    by_id = {r.id: r for r in recs}
    assert by_id["custom_fan_call"].is_question is True
    assert by_id["custom_street_call"].reference_text == "cancel mat karo"
    assert all("\\" not in (r.audio_path or "") for r in recs)


def test_guard_parallel_runs_spectral_only_once(tmp_path: Path):
    import asyncio
    import numpy as np
    import soundfile as sf
    from vaanieval.guard import VaaniGuard
    from vaanieval.spectral import analyze_spectral as real_analyze

    wav = tmp_path / "clip.wav"
    t = np.linspace(0, 1.0, 16000, endpoint=False)
    sf.write(str(wav), (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), 16000)

    guard = VaaniGuard(model_pipeline=None)

    async def fake_stt() -> str:
        await asyncio.sleep(0.01)
        return "refund approved"

    with patch("vaanieval.guard.analyze_spectral", wraps=real_analyze) as spy:
        txt, decision = asyncio.run(guard.check_parallel_with_stt(wav, fake_stt(), prev_turn="Refund was processed."))
    assert txt == "refund approved"
    assert spy.call_count == 1
    assert decision.action.value in ("PROCEED", "CONFIRM", "RETRY", "ESCALATE")

