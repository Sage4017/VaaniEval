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

    # Punctuation '?' vs '.' flip MUST fail as text_punctuation mismatch (NOT acoustic prosody flip!)
    pros = score_pair("refund approved?", "refund approved.", is_question_ref=True, is_question_hyp=False)
    assert pros["question_mark_mismatch"] is True
    assert pros["acoustic_prosody_mismatch"] is False
    assert pros["prosody_evidence_source"] == "text_punctuation"
    assert pros["prosody_flip"] is False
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


def test_sarvam_client_fault_suite_500_503_timeout_retry_after_and_tts_cache(tmp_path: Path):
    import httpx
    from vaanieval.adapters.sarvam import mime_for_audio

    assert mime_for_audio(Path("a.wav")) == "audio/wav"
    assert mime_for_audio(Path("a.mp3")) == "audio/mpeg"
    assert mime_for_audio(Path("a.webm")) == "audio/webm"
    assert mime_for_audio(Path("a.m4a")) == "audio/mp4"
    assert mime_for_audio(Path("a.ogg")) == "audio/ogg"
    assert mime_for_audio(Path("a.flac")) == "audio/flac"

    wav = tmp_path / "sample.webm"
    wav.write_bytes(b"\x1a\x45\xdf\xa3" + b"\x00" * 64)

    # ReadTimeout exhaustion must preserve error_type == "ReadTimeout" (matching fault_cases.yaml)
    client_timeout = MagicMock()
    client_timeout.__enter__.return_value = client_timeout
    client_timeout.post.side_effect = httpx.ReadTimeout("timed out")
    with patch("vaanieval.adapters.sarvam.httpx.Client", return_value=client_timeout), patch("vaanieval.adapters.sarvam.time.sleep"):
        sc = SarvamClient(api_key="test-key", max_retries=1)
        res = sc.speech_to_text(wav, language_code="hi-IN")
    assert res.error_type == "ReadTimeout"
    assert res.http_status is None
    assert client_timeout.post.call_count == 2

    # HTTP 503 exhaustion -> HTTP_503
    resp_503 = MagicMock(status_code=503, text="service unavailable", headers={})
    client_503 = MagicMock()
    client_503.__enter__.return_value = client_503
    client_503.post.return_value = resp_503
    with patch("vaanieval.adapters.sarvam.httpx.Client", return_value=client_503), patch("vaanieval.adapters.sarvam.time.sleep"):
        sc = SarvamClient(api_key="test-key", max_retries=1)
        res = sc.speech_to_text(wav, language_code="hi-IN")
    assert res.error_type == "HTTP_503"
    assert res.http_status == 503

    # Retry-After header honored on HTTP 429
    resp_429 = MagicMock(status_code=429, text="slow down", headers={"Retry-After": "1.25"})
    resp_200 = MagicMock(status_code=200, headers={})
    resp_200.json.return_value = {"transcript": "ok"}
    client_429 = MagicMock()
    client_429.__enter__.return_value = client_429
    client_429.post.side_effect = [resp_429, resp_200]
    with patch("vaanieval.adapters.sarvam.httpx.Client", return_value=client_429), patch("vaanieval.adapters.sarvam.time.sleep") as mock_sleep:
        sc = SarvamClient(api_key="test-key", max_retries=2)
        res = sc.speech_to_text(wav, language_code="hi-IN")
    assert res.http_status == 200
    mock_sleep.assert_called_once_with(1.25)

    # text_to_speech() caches in SQLite so 2nd call hits cache (0 network)
    tts_resp = MagicMock(status_code=200, headers={})
    tts_resp.json.return_value = {"audios": ["UklGRg=="]}
    client_tts = MagicMock()
    client_tts.__enter__.return_value = client_tts
    client_tts.post.return_value = tts_resp
    with APICache(tmp_path / "tts.sqlite3") as cache:
        with patch("vaanieval.adapters.sarvam.httpx.Client", return_value=client_tts):
            sc = SarvamClient(api_key="test-key", cache=cache)
            out1 = sc.text_to_speech("namaste", target_language_code="hi-IN")
            out2 = sc.text_to_speech("namaste", target_language_code="hi-IN")
        assert out1["audios"] == ["UklGRg=="]
        assert out2.get("cached") is True
        assert client_tts.post.call_count == 1
        assert cache.stats()["entries"] == 1


def test_webhook_adapter_success_error_and_missing_file(tmp_path: Path):
    from vaanieval.adapters.webhook import WebhookAdapter

    adapter = WebhookAdapter("http://127.0.0.1:9999/stt", model_label="demo-hook")
    missing = adapter.transcribe(tmp_path / "nope.wav")
    assert missing.error_type == "FileNotFound"

    wav = tmp_path / "call.wav"
    wav.write_bytes(b"RIFF" + b"\x00" * 44)
    resp_ok = MagicMock(status_code=200)
    resp_ok.json.return_value = {"transcript": "refund approved"}
    client_mock = MagicMock()
    client_mock.__enter__.return_value = client_mock
    client_mock.post.return_value = resp_ok
    with patch("vaanieval.adapters.webhook.httpx.Client", return_value=client_mock):
        res = adapter.transcribe(wav, language_code="hi-IN", keyterms=["refund"])
    assert res.http_status == 200 and res.text == "refund approved" and res.provider == "webhook"

    resp_err = MagicMock(status_code=502, text="bad gateway")
    client_mock.post.return_value = resp_err
    with patch("vaanieval.adapters.webhook.httpx.Client", return_value=client_mock):
        res_err = adapter.transcribe(wav)
    assert res_err.http_status == 502 and res_err.error_type == "HTTP_502"


def test_fastapi_server_endpoints_validation_and_single_fft(tmp_path: Path):
    import io
    import numpy as np
    import soundfile as sf
    from fastapi.testclient import TestClient
    from vaanieval import server as srv
    from vaanieval.spectral import analyze_spectral as real_analyze

    # Verify null-byte guard in _safe_resolve_under
    assert _safe_resolve_under(tmp_path, "ok\x00.json") is None
    assert _safe_resolve_under(tmp_path, ".") is None

    client = TestClient(srv.app)

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["mode"] == "live"

    r_runs = client.get("/api/runs")
    assert r_runs.status_code == 200
    assert isinstance(r_runs.json()["runs"], list)

    # Path traversal & bad extensions rejected
    assert client.get("/api/runs/..%2F.env").status_code == 404
    assert client.get("/api/audio/..%2Fetc/clip.wav").status_code in (400, 404)
    assert client.get("/api/audio/bad..id/clip.wav").status_code == 400
    assert client.get("/api/audio/baseline/malware.exe").status_code == 400

    # Validation checks on /api/predict and /api/transcribe
    assert client.post("/api/predict", files={"file": ("bad.exe", b"abc", "application/octet-stream")}).status_code == 400
    assert client.post("/api/predict", files={"file": ("empty.wav", b"", "audio/wav")}).status_code == 400
    assert client.post("/api/predict", data={"cost_fn": "-1"}, files={"file": ("a.wav", b"123", "audio/wav")}).status_code == 400
    assert client.post("/api/transcribe", data={"mode": "invalid_mode"}, files={"file": ("a.wav", b"123", "audio/wav")}).status_code == 400

    # Real tiny WAV -> 200 and analyze_spectral runs ONCE (not twice!)
    buf = io.BytesIO()
    t = np.linspace(0, 0.8, 12800, endpoint=False)
    sf.write(buf, (0.2 * np.sin(2 * np.pi * 210 * t)).astype(np.float32), 16000, format="WAV")
    wav_bytes = buf.getvalue()

    with patch("vaanieval.server.analyze_spectral", wraps=real_analyze) as spy:
        resp = client.post(
            "/api/predict",
            data={"text": "refund approved", "prev_turn": "Your refund was processed.", "language": "hi-IN"},
            files={"file": ("test.wav", wav_bytes, "audio/wav")},
        )
    assert resp.status_code == 200
    body = resp.json()
    assert body["decision"]["action"] in ("PROCEED", "CONFIRM", "RETRY", "ESCALATE")
    assert len(body["psd_freqs_hz"]) == 64
    assert spy.call_count == 1


def test_cli_triage_and_html_report(tmp_path: Path):
    import argparse
    import json
    from vaanieval.cli import _cmd_triage
    from vaanieval.report import render_html_report

    # Missing file -> exit 1; invalid --top -> exit 2
    assert _cmd_triage(argparse.Namespace(run=str(tmp_path / "missing.json"), top=5, out="")) == 1
    dummy_run = tmp_path / "run.json"
    sample_payload = {
        "summary": {"n": 1, "n_eff": 1.0, "n_groups": 1, "estimated_icc": 0.0, "acoustic_summary": {"median_snr_db": 22.0, "hum_detected_count": 0}, "failure_rate": {"rate": 1.0}},
        "results": [
            EvalResult(
                clip=ClipRecord(id="c1", source_dataset="ds", group_id="g1", reference_text="cancel mat karo"),
                transcription=TranscriptionResult(provider="sarvam", model="saaras:v4", text="cancel karo"),
                fair_wer=0.3333,
                vanilla_wer=0.3333,
                failure_bucket=FailureBucket.LINGUISTIC_DOMAIN_FAIL,
                is_failure=True,
                deceptive_pass=True,
                reasons=["Negation mismatch"],
            ).model_dump()
        ],
    }
    dummy_run.write_text(json.dumps(sample_payload), encoding="utf-8")
    assert _cmd_triage(argparse.Namespace(run=str(dummy_run), top=0, out="")) == 2

    out_triage = tmp_path / "triage.json"
    assert _cmd_triage(argparse.Namespace(run=str(dummy_run), top=5, out=str(out_triage))) == 0
    ranked = json.loads(out_triage.read_text(encoding="utf-8"))
    assert len(ranked) == 1 and ranked[0]["id"] == "c1" and ranked[0]["rank"] == 1

    html_path = render_html_report(
        sample_payload,
        out_path=tmp_path / "report.html",
        three_arm={
            "n_clips": 16,
            "arm_a_default": {"mean_fair_wer": 0.312},
            "arm_c_vaanieval_autofix": {"mean_fair_wer": 0.141},
            "paired_tests": {"arm_c_vs_arm_a": {"p_value": 0.0012}},
        },
    )
    html_text = html_path.read_text(encoding="utf-8")
    assert "Fair WER (Raw)" in html_text
    assert "3-Arm Auto-Fix Ablation" in html_text
    assert "viewBox=\"0 0 32 32\"" in html_text


def test_guard_confirm_prompts_distinguish_acoustic_vs_prosody():
    from vaanieval.guard import REGIONAL_PROMPTS, VaaniGuard
    from vaanieval.schemas import ProsodyFeatures

    guard = VaaniGuard(model_pipeline=None, cost_fn=5.0, cost_fp=1.0)
    borderline_spec = SpectralFeatures(
        duration_s=2.0,
        rms_db=-22.0,
        snr_est_db=11.0,
        low_freq_ratio=0.1,
        phone_band_ratio=0.88,
        high_freq_ratio=0.02,
        spectral_centroid_hz=1100.0,
        spectral_bandwidth_hz=600.0,
        spectral_flatness=0.04,
        hum_50hz_zscore=1.0,
        clipping_ratio=0.0,
        zero_crossing_rate=0.04,
    )
    clear_statement = ProsodyFeatures(
        speaker_median_f0_hz=150.0,
        f0_terminal_slope_st_s=-5.0,
        f0_end_to_median_st=-2.5,
        tail_energy_slope_db_s=-3.0,
        voicing_confidence=0.8,
    )
    d_acoustic = guard._decide_from_features(borderline_spec, clear_statement, text="contraversy chal rahi hai", language="hi-IN")
    assert d_acoustic.action.value == "CONFIRM"
    assert d_acoustic.suggested_reply == REGIONAL_PROMPTS["hi-IN"]["CONFIRM"]
    assert "pooch rahe hain" not in d_acoustic.suggested_reply

    ambig_prosody = ProsodyFeatures(
        speaker_median_f0_hz=150.0,
        f0_terminal_slope_st_s=4.0,
        f0_end_to_median_st=1.5,
        tail_energy_slope_db_s=0.2,
        voicing_confidence=0.8,
        prev_turn_echo_overlap=0.6,
    )
    d_prosody = guard._decide_from_features(borderline_spec, ambig_prosody, text="refund approved", language="hi-IN")
    assert d_prosody.action.value == "CONFIRM"
    assert d_prosody.suggested_reply == REGIONAL_PROMPTS["hi-IN"]["CONFIRM_PROSODY"]


def test_hallucination_loop_and_silence_hallucination():
    from vaanieval.guard import VaaniGuard
    from vaanieval.schemas import ProsodyFeatures
    from vaanieval.score import is_hallucination_loop

    # Real ASR repetition loops MUST be flagged
    assert is_hallucination_loop("धन्यवाद धन्यवाद धन्यवाद") is True
    assert is_hallucination_loop("thank you thank you thank you") is True
    # Natural 3x short Hindi backchannel ('जी जी जी') MUST NOT false-positive
    assert is_hallucination_loop("जी जी जी लेकिन उसमें एंगल आ जाता है") is False

    silent_spec = SpectralFeatures(
        duration_s=2.0,
        rms_db=-54.0,
        snr_est_db=2.0,
        low_freq_ratio=0.3,
        phone_band_ratio=0.6,
        high_freq_ratio=0.1,
        spectral_centroid_hz=800.0,
        spectral_bandwidth_hz=500.0,
        spectral_flatness=0.5,
        hum_50hz_zscore=0.5,
        clipping_ratio=0.0,
        zero_crossing_rate=0.05,
    )
    res = score_pair("hello", "धन्यवाद धन्यवाद धन्यवाद", spectral=silent_spec)
    assert res["is_failure"] is True
    assert res["failure_bucket"] == FailureBucket.ACOUSTIC_FAIL

    guard = VaaniGuard(model_pipeline=None)
    pros = ProsodyFeatures(
        speaker_median_f0_hz=0.0,
        f0_terminal_slope_st_s=0.0,
        f0_end_to_median_st=0.0,
        tail_energy_slope_db_s=0.0,
        voicing_confidence=0.0,
    )
    d = guard._decide_from_features(silent_spec, pros, text="धन्यवाद धन्यवाद धन्यवाद", language="hi-IN")
    assert d.action.value == "RETRY"
    assert d.bucket_hint == FailureBucket.ACOUSTIC_FAIL


def test_vad_mid_sentence_cutoff_detection():
    import numpy as np
    from vaanieval.guard import REGIONAL_PROMPTS, VaaniGuard
    from vaanieval.spectral import analyze_spectral

    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    tone = (0.25 * np.sin(2 * np.pi * 240 * t)).astype(np.float32)

    # Normal utterance fading to silence over final 200 ms -> low cutoff ratio
    faded = tone.copy()
    faded[-int(0.20 * sr) :] = 0.0
    spec_ok = analyze_spectral(faded, sr)
    assert spec_ok.tail_cutoff_ratio < 0.2

    # Abruptly chopped mid-word utterance (full amplitude right to last sample) -> >= 0.90 -> RETRY_CUTOFF
    spec_cut = analyze_spectral(tone, sr)
    assert spec_cut.tail_cutoff_ratio >= 0.90
    guard = VaaniGuard(model_pipeline=None)
    d = guard.check_waveform(tone, sr, text="mera account number hai", language="hi-IN")
    assert d.action.value == "RETRY"
    assert d.suggested_reply == REGIONAL_PROMPTS["hi-IN"]["RETRY_CUTOFF"]


def test_multi_indic_negation_and_confusable_numerals():
    from vaanieval.score import has_negation

    # Multi-Indic negations (Tamil, Telugu, Kannada, Gujarati)
    assert has_negation("எனக்கு இந்த ஆர்டர் வேண்டாம்") is True
    assert has_negation("నాకు ఈ ఆర్డర్ వద్దు") is True
    assert has_negation("ನನಗೆ ಈ ಆರ್ಡರ್ ಬೇಡ") is True
    assert has_negation("મારે આ ઓર્ડર નથી જોઈતો") is True

    # Confusable Hindi numbers: 17 ('सत्रह') vs 70 ('सत्तर') and 15 ('पंद्रह') vs 50 ('पचास')
    assert normalize_indic("सत्रह रुपये") == ["17", "inr"]
    assert normalize_indic("सत्तर रुपये") == ["70", "inr"]
    miss = score_pair("पंद्रह रुपये भेज दो", "पचास रुपये भेज दो")
    assert miss["entity_mismatch"] is True
    assert miss["is_failure"] is True


def test_guard_8khz_pstn_narrowband_does_not_false_alarm():
    from vaanieval.guard import VaaniGuard
    from vaanieval.schemas import ProsodyFeatures

    guard = VaaniGuard.from_bundle("models", cost_fn=5.0, cost_fp=1.0)
    pstn_clean = SpectralFeatures(
        duration_s=4.0,
        rms_db=-20.0,
        snr_est_db=31.0,
        low_freq_ratio=0.30,
        phone_band_ratio=0.6996,
        high_freq_ratio=0.0004,
        spectral_centroid_hz=920.0,
        spectral_bandwidth_hz=680.0,
        spectral_flatness=0.015,
        hum_50hz_zscore=0.5,
        clipping_ratio=0.0,
        zero_crossing_rate=0.05,
    )
    stmt = ProsodyFeatures(
        speaker_median_f0_hz=180.0,
        f0_terminal_slope_st_s=-4.0,
        f0_end_to_median_st=-1.5,
        tail_energy_slope_db_s=-2.0,
        voicing_confidence=0.8,
    )
    d = guard._decide_from_features(pstn_clean, stmt, text="आपका ऑर्डर कन्फर्म हो गया है।", language="hi-IN")
    assert d.action.value == "PROCEED"
    assert d.risk_score < d.risk_threshold
    assert "PSTN" in d.reasons[0]


def test_punctuation_vs_acoustic_prosody_separation():
    from vaanieval.schemas import ProsodyFeatures

    # Case 1: Punctuation changes ('?' -> '.'), but audio F0 is rising (matches question!)
    rising_prosody = ProsodyFeatures(
        speaker_median_f0_hz=160.0,
        f0_terminal_slope_st_s=6.5,
        f0_end_to_median_st=3.2,
        tail_energy_slope_db_s=1.0,
        voicing_confidence=0.85,
    )
    r1 = score_pair(
        "refund approved?",
        "refund approved.",
        is_question_ref=True,
        is_question_hyp=False,
        prosody=rising_prosody,
    )
    assert r1["question_mark_mismatch"] is True
    assert r1["acoustic_prosody_mismatch"] is False
    assert r1["prosody_flip"] is False
    assert r1["prosody_evidence_source"] == "text_punctuation"

    # Case 2: Punctuation matches ('?' -> '?'), but audio F0 is strongly falling (contradicts question!)
    falling_prosody = ProsodyFeatures(
        speaker_median_f0_hz=160.0,
        f0_terminal_slope_st_s=-6.0,
        f0_end_to_median_st=-3.0,
        tail_energy_slope_db_s=-2.0,
        voicing_confidence=0.85,
    )
    r2 = score_pair(
        "refund approved?",
        "refund approved?",
        is_question_ref=True,
        is_question_hyp=True,
        prosody=falling_prosody,
    )
    assert r2["question_mark_mismatch"] is False
    assert r2["acoustic_prosody_mismatch"] is True
    assert r2["prosody_flip"] is True
    assert r2["prosody_evidence_source"] == "acoustic_f0"
    assert r2["is_failure"] is True

    # Case 3: Both punctuation AND audio F0 contradict reference question
    r3 = score_pair(
        "refund approved?",
        "refund approved.",
        is_question_ref=True,
        is_question_hyp=False,
        prosody=falling_prosody,
    )
    assert r3["question_mark_mismatch"] is True
    assert r3["acoustic_prosody_mismatch"] is True
    assert r3["prosody_evidence_source"] == "both"


def test_typed_entity_slot_matching_detects_swaps_missing_extra():
    # Swapped OTP and backup code with explicit slot schema MUST be detected
    slots = [
        {"field": "otp", "value": "502"},
        {"field": "backup_code", "value": "301"},
    ]
    swap_typed = score_pair(
        "otp 502 and backup code 301",
        "otp 301 and backup code 502",
        critical_entities=slots,
    )
    assert swap_typed["entity_mismatch"] is True
    assert swap_typed["is_failure"] is True
    assert len(swap_typed["entity_report"]["swapped_slots"]) == 2

    # Swapped values WITHOUT explicit slot schema MUST still be detected (order-preserving, never sorted)
    swap_untyped = score_pair(
        "otp 502 backup 301",
        "otp 301 backup 502",
    )
    assert swap_untyped["entity_mismatch"] is True
    assert len(swap_untyped["entity_report"]["swapped_slots"]) == 2

    # Missing value reported distinctly
    miss = score_pair("otp 502 backup 301", "otp 502 backup")
    assert miss["entity_mismatch"] is True
    assert miss["entity_report"]["missing_values"] == [{"field": "numeric", "expected": "301"}]
    assert miss["entity_report"]["extra_values"] == []

    # Extra value reported distinctly
    extra = score_pair("otp 502", "otp 502 code 999")
    assert extra["entity_mismatch"] is True
    assert extra["entity_report"]["extra_values"] == [{"field": "numeric", "actual": "999"}]

    # Repeated values: dropping one duplicate MUST be detected
    rep = score_pair("code 502 and backup 502", "code 502 and backup")
    assert rep["entity_mismatch"] is True
    assert rep["entity_report"]["missing_values"] == [{"field": "numeric", "expected": "502"}]

    # Format normalization preserves field/value associations
    fmt = score_pair(
        "amount 1,50,000 rs and flat ४०२",
        "amount 150000 inr and flat 402",
        critical_entities=[{"field": "amount", "value": "1,50,000"}, {"field": "flat", "value": "४०२"}],
    )
    assert fmt["entity_mismatch"] is False


def test_server_bounded_upload_limit():
    import asyncio
    from fastapi import HTTPException
    from vaanieval.server import MAX_UPLOAD_BYTES, _read_upload_bounded

    class _FakeUpload:
        def __init__(self, total_bytes: int):
            self.remaining = total_bytes
            self.bytes_read = 0

        async def read(self, n: int = -1) -> bytes:
            if self.remaining <= 0:
                return b""
            take = self.remaining if n < 0 else min(n, self.remaining)
            self.remaining -= take
            self.bytes_read += take
            return b"\x00" * take

    # Below limit -> accepted
    u_below = _FakeUpload(MAX_UPLOAD_BYTES - 1)
    assert len(asyncio.run(_read_upload_bounded(u_below, max_bytes=MAX_UPLOAD_BYTES))) == MAX_UPLOAD_BYTES - 1

    # Exactly at limit -> accepted
    u_exact = _FakeUpload(MAX_UPLOAD_BYTES)
    assert len(asyncio.run(_read_upload_bounded(u_exact, max_bytes=MAX_UPLOAD_BYTES))) == MAX_UPLOAD_BYTES

    # Above limit -> rejected with 413 WITHOUT reading the full oversized body
    u_over = _FakeUpload(MAX_UPLOAD_BYTES * 4)
    try:
        asyncio.run(_read_upload_bounded(u_over, max_bytes=MAX_UPLOAD_BYTES))
        assert False, "Expected HTTPException 413"
    except HTTPException as exc:
        assert exc.status_code == 413
    assert u_over.bytes_read <= MAX_UPLOAD_BYTES + 1
    assert u_over.bytes_read < MAX_UPLOAD_BYTES * 4

    # End-to-end FastAPI TestClient 413 check on /api/predict and /api/transcribe
    from fastapi.testclient import TestClient
    from vaanieval import server as srv

    client = TestClient(srv.app)
    oversized = b"\x00" * (MAX_UPLOAD_BYTES + 1024)
    r_pred = client.post("/api/predict", files={"file": ("big.wav", oversized, "audio/wav")})
    assert r_pred.status_code == 413
    r_tx = client.post("/api/transcribe", files={"file": ("big.wav", oversized, "audio/wav")})
    assert r_tx.status_code == 413


def test_portable_json_model_weights_parity(tmp_path: Path):
    import numpy as np
    from vaanieval.guard import VaaniGuard, export_portable_weights

    # Export current bundle into temp JSON and verify VaaniGuard loads it with matching output
    json_path = export_portable_weights("models", tmp_path / "model_weights.json")
    assert json_path.exists()

    g_json = VaaniGuard.from_bundle(tmp_path)
    g_pkl = VaaniGuard.from_bundle("models")
    sr = 16000
    t = np.linspace(0, 1.0, sr, endpoint=False)
    y = (0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32)

    d_json = g_json.check_waveform(y, sr, text="refund approved")
    d_pkl = g_pkl.check_waveform(y, sr, text="refund approved")
    assert d_json.action == d_pkl.action
    assert abs(d_json.risk_score - d_pkl.risk_score) < 1e-3
    assert d_json.ood_flagged == d_pkl.ood_flagged

