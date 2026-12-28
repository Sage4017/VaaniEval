"""CLI entrypoint for VaaniEval (`vaanieval ...`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from vaanieval.adapters.sarvam import SarvamClient, SarvamSTTAdapter
from vaanieval.adapters.webhook import WebhookAdapter
from vaanieval.adapters.whisper_local import WhisperLocalAdapter
from vaanieval.autofix import compare_paired_runs, extract_keyterm_fixes
from vaanieval.cache import APICache
from vaanieval.calibrate import run_calibration
from vaanieval.datasets_loader import fetch_indic_diarbench_slice, fetch_mucs_hinglish_slice, load_custom_clips, load_manifest, save_manifest
from vaanieval.guard import VaaniGuard, benchmark_guard_latency
from vaanieval.predict import train_acoustic_risk_model
from vaanieval.report import render_html_report
from vaanieval.runner import estimate_run_credits, run_evaluation
from vaanieval.schemas import EvalResult
from vaanieval.spectral import load_audio_mono_16k
from vaanieval.triage import rank_calls_for_review


def _cmd_fetch(args: argparse.Namespace) -> int:
    recs = []
    recs.extend(
        fetch_indic_diarbench_slice(
            max_recordings_per_lang=args.recordings,
            max_questions_per_lang=args.questions,
            max_statements_per_lang=args.statements,
        )
    )
    if not args.skip_mucs:
        recs.extend(fetch_mucs_hinglish_slice(max_clips=args.mucs))
    if args.custom_dir:
        custom_recs = load_custom_clips(args.custom_dir)
        if custom_recs:
            recs.extend(custom_recs)
            print(f"Included {len(custom_recs)} custom clips from {args.custom_dir}")
    path = save_manifest(recs, args.out)
    print(f"Saved {len(recs)} real CC-BY-4.0 clips -> {path}")
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    clips = load_manifest(args.manifest)
    if not clips:
        print(f"No clips found in {args.manifest}. Run `vaanieval fetch` first.", file=sys.stderr)
        return 1
    if args.limit:
        clips = clips[: args.limit]
    est = estimate_run_credits(clips)
    print(f"Clips: {len(clips)} | Est. Sarvam STT credits (if uncached): ~{est:.2f}")
    if args.dry_run:
        return 0
    if args.target == "sarvam" and est > args.max_credits:
        print(f"Blocked by --max-credits {args.max_credits} (est {est:.2f}).", file=sys.stderr)
        return 2

    adapter = None
    cache = None
    if args.target == "sarvam":
        cache = APICache()
        client = SarvamClient(cache=cache)
        if not client.configured:
            print("SARVAM_API_KEY not set — running analysis-only mode (Fourier + F0 + triage).", file=sys.stderr)
        else:
            adapter = SarvamSTTAdapter(client, model="saaras:v4")
    elif args.target == "webhook":
        if not args.webhook_url:
            print("--webhook-url is required when --target webhook is selected.", file=sys.stderr)
            return 2
        adapter = WebhookAdapter(args.webhook_url)
    elif args.target == "whisper":
        adapter = WhisperLocalAdapter(model_size=args.whisper_size)

    kt_override = None
    if args.keyterms_file:
        data = json.loads(Path(args.keyterms_file).read_text(encoding="utf-8"))
        kt_override = [x["term"] if isinstance(x, dict) else str(x) for x in data][:50]

    try:
        payload = run_evaluation(
            clips,
            adapter=adapter,
            keyterms_override=kt_override,
            use_clip_keyterms=args.use_clip_keyterms,
            spectrogram_dir=args.spectrogram_dir,
            out_json=args.out,
            mode=args.mode,
        )
    finally:
        if cache is not None:
            print("Cache:", cache.stats())
            cache.close()

    print(f"Wrote run -> {args.out} | n={payload['summary']['n']} | n_eff={payload['summary']['n_eff']}")
    return 0


def _cmd_calibrate(args: argparse.Namespace) -> int:
    rep = run_calibration(args.controls, out_path=args.out)
    print(
        f"Calibration ({rep['n_controls']} controls): "
        f"VaaniEval AUC={rep['auc_vaanieval']:.3f} vs Vanilla WER AUC={rep['auc_vanilla_wer']:.3f} "
        f"(delta={rep['delta_auc']['delta']:+.3f}, kappa={rep['kappa_vaanieval']:.3f})"
    )
    return 0


def _cmd_train(args: argparse.Namespace) -> int:
    data = json.loads(Path(args.run).read_text(encoding="utf-8"))
    results = [EvalResult(**r) for r in data.get("results", [])]
    card = train_acoustic_risk_model(results, out_dir=args.out)
    print(f"Model card -> {args.out}/model_card.json | label_source={card.get('label_source')}")
    if card.get("prosody_ablation", {}).get("available"):
        m = card["prosody_ablation"]["models"]
        print(
            f"Prosody '?' vs '.' Ablation (n={card['prosody_ablation']['n']}): "
            f"Text={m['text_only']['auc']:.3f} | F0={m['fourier_f0_only']['auc']:.3f} | Fusion={m['fusion']['auc']:.3f}"
        )
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    b = [EvalResult(**r) for r in json.loads(Path(args.base).read_text(encoding="utf-8")).get("results", [])]
    c = [EvalResult(**r) for r in json.loads(Path(args.cand).read_text(encoding="utf-8")).get("results", [])]
    gate = compare_paired_runs(b, c, min_practical_drop=args.min_practical_drop)
    print(f"[{gate['status']}] {gate['reason']}")
    return int(gate["exit_code"])


def _cmd_autofix(args: argparse.Namespace) -> int:
    results = [EvalResult(**r) for r in json.loads(Path(args.run).read_text(encoding="utf-8")).get("results", [])]
    kts = extract_keyterm_fixes(results, max_terms=args.max_terms)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps([k.model_dump() for k in kts], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Extracted {len(kts)} ranked keyterms -> {out}")
    return 0


def _cmd_triage(args: argparse.Namespace) -> int:
    run_path = Path(args.run)
    if not run_path.exists():
        print(f"Run file not found: {run_path}", file=sys.stderr)
        return 1
    if args.top <= 0:
        print("--top must be a positive integer.", file=sys.stderr)
        return 2
    data = json.loads(run_path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or not isinstance(data.get("results"), list):
        print(f"Invalid eval run JSON (missing 'results' list): {run_path}", file=sys.stderr)
        return 1
    results = [EvalResult(**r) for r in data["results"]]
    ranked = rank_calls_for_review(results, top_n=args.top)
    items = [
        {
            "rank": idx + 1,
            "id": r.clip.id,
            "triage_score": r.triage_score,
            "failure_bucket": r.failure_bucket.value,
            "deceptive_pass": r.deceptive_pass,
            "cohort_tag": r.clip.cohort_tag,
            "snr_est_db": r.spectral.snr_est_db if r.spectral else None,
            "recommended_fix": r.recommended_fix,
        }
        for idx, r in enumerate(ranked)
    ]
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(items, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Ranked top {len(items)} calls -> {out}")
    else:
        print(json.dumps(items, indent=2, ensure_ascii=False))
    return 0


def _cmd_predict(args: argparse.Namespace) -> int:
    guard = VaaniGuard.from_bundle(args.bundle, cost_fn=args.cost_fn, cost_fp=args.cost_fp)
    d = guard.check(args.audio, text=args.text, prev_turn=args.prev_turn, language=args.language)
    print(json.dumps(d.model_dump(), indent=2, ensure_ascii=False))
    if args.bench:
        y, sr = load_audio_mono_16k(args.audio)
        print("Latency benchmark:", benchmark_guard_latency(guard, y, sr, runs=30))
    return 0


def _cmd_report(args: argparse.Namespace) -> int:
    run_payload = json.loads(Path(args.run).read_text(encoding="utf-8"))
    cal = json.loads(Path(args.calibration).read_text(encoding="utf-8")) if args.calibration and Path(args.calibration).exists() else None
    mc = json.loads(Path(args.model_card).read_text(encoding="utf-8")) if args.model_card and Path(args.model_card).exists() else None
    ab = json.loads(Path(args.ablation).read_text(encoding="utf-8")) if args.ablation and Path(args.ablation).exists() else None
    out = render_html_report(run_payload, out_path=args.html, calibration=cal, model_card=mc, three_arm=ab)
    print(f"Wrote standalone HTML report -> {out}")
    return 0


def _cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    uvicorn.run("vaanieval.server:app", host="127.0.0.1", port=args.port, reload=False)
    return 0


def main() -> None:
    p = argparse.ArgumentParser(prog="vaanieval", description="Voice QA & Auto-Fix Copilot for Indian Voice AI")
    sub = p.add_subparsers(dest="cmd", required=True)

    pf = sub.add_parser("fetch", help="Pull real ungated CC-BY-4.0 Indic audio slices")
    pf.add_argument("--recordings", type=int, default=6)
    pf.add_argument("--questions", type=int, default=14)
    pf.add_argument("--statements", type=int, default=18)
    pf.add_argument("--mucs", type=int, default=16)
    pf.add_argument("--skip-mucs", action="store_true")
    pf.add_argument("--custom-dir", default="data/custom")
    pf.add_argument("--out", default="data/manifest.jsonl")
    pf.set_defaults(func=_cmd_fetch)

    pr = sub.add_parser("run", help="Analyze real audio + optional ASR evaluation (sarvam/webhook/whisper)")
    pr.add_argument("--manifest", default="data/manifest.jsonl")
    pr.add_argument("--target", choices=["analysis-only", "sarvam", "webhook", "whisper"], default="analysis-only")
    pr.add_argument("--webhook-url", default="")
    pr.add_argument("--whisper-size", default="small")
    pr.add_argument("--mode", default="transcribe")
    pr.add_argument("--limit", type=int, default=0)
    pr.add_argument("--dry-run", action="store_true")
    pr.add_argument("--max-credits", type=float, default=150.0)
    pr.add_argument("--keyterms-file", default="")
    pr.add_argument("--use-clip-keyterms", action="store_true")
    pr.add_argument("--spectrogram-dir", default="")
    pr.add_argument("--out", default="runs/baseline.json")
    pr.set_defaults(func=_cmd_run)

    pc = sub.add_parser("calibrate", help="Run meta-calibration against labeled trap controls")
    pc.add_argument("--controls", default="suites/calibration_controls.yaml")
    pc.add_argument("--out", default="runs/calibration.json")
    pc.set_defaults(func=_cmd_calibrate)

    pt = sub.add_parser("train-predictor", aliases=["train"], help="Train leak-free ML risk model + 3-way prosody ablation")
    pt.add_argument("--run", default="runs/baseline.json")
    pt.add_argument("--out", default="models")
    pt.set_defaults(func=_cmd_train)

    pm = sub.add_parser("compare", help="3-state statistical CI regression gate (exit 0/1)")
    pm.add_argument("base")
    pm.add_argument("cand")
    pm.add_argument("--min-practical-drop", type=float, default=0.02)
    pm.set_defaults(func=_cmd_compare)

    pa = sub.add_parser("autofix", help="Extract ranked <=50 saaras:v4 keyterms")
    pa.add_argument("--run", default="runs/baseline.json")
    pa.add_argument("--max-terms", type=int, default=50)
    pa.add_argument("--out", default="runs/keyterms.json")
    pa.set_defaults(func=_cmd_autofix)

    ptg = sub.add_parser("triage", help="Rank top-N calls to inspect first (works zero-label)")
    ptg.add_argument("--run", default="runs/baseline.json")
    ptg.add_argument("--top", type=int, default=10)
    ptg.add_argument("--out", default="")
    ptg.set_defaults(func=_cmd_triage)

    pp = sub.add_parser("predict", help="Run VaaniGuard (<50ms CPU) on a single clip")
    pp.add_argument("audio")
    pp.add_argument("--bundle", default="models")
    pp.add_argument("--text", default="")
    pp.add_argument("--prev-turn", default="")
    pp.add_argument("--language", default="hi-IN")
    pp.add_argument("--cost-fn", type=float, default=5.0)
    pp.add_argument("--cost-fp", type=float, default=1.0)
    pp.add_argument("--bench", action="store_true")
    pp.set_defaults(func=_cmd_predict)

    prp = sub.add_parser("report", help="Render standalone single-file HTML report")
    prp.add_argument("run")
    prp.add_argument("--calibration", default="runs/calibration.json")
    prp.add_argument("--model-card", default="models/model_card.json")
    prp.add_argument("--ablation", default="web/public/demo/three_arm_ablation.json")
    prp.add_argument("--html", default="out/report.html")
    prp.set_defaults(func=_cmd_report)

    ps = sub.add_parser("serve", help="Start local FastAPI + web UI server")
    ps.add_argument("--port", type=int, default=8080)
    ps.set_defaults(func=_cmd_serve)

    args = p.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
