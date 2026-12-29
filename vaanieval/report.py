"""Self-contained single-file dark-editorial HTML report generator."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Optional

_LOGO_SVG = (
    '<svg width="26" height="26" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
    '<defs><mask id="vslice"><rect width="32" height="32" fill="#fff"/>'
    '<line x1="6" y1="22.8" x2="26" y2="12.6" stroke="#000" stroke-width="2.1"/></mask>'
    '<clipPath id="vcap"><polygon points="19,4 28,4 28,12.5 19,17.2"/></clipPath></defs>'
    '<rect width="32" height="32" rx="7.5" fill="#0b0c0e" stroke="#2d3139"/>'
    '<g mask="url(#vslice)">'
    '<rect x="7.5" y="14.5" width="4.4" height="11.5" rx="2.2" fill="#fff"/>'
    '<rect x="13.8" y="10.2" width="4.4" height="15.8" rx="2.2" fill="#fff"/>'
    '<rect x="20.1" y="6.0" width="4.4" height="20.0" rx="2.2" fill="#fff"/>'
    '<rect x="20.1" y="6.0" width="4.4" height="20.0" rx="2.2" fill="#2f81f7" clip-path="url(#vcap)"/>'
    "</g></svg>"
)


def _fmt_pct(val: Optional[float]) -> str:
    if val is None:
        return "—"
    return f"{val * 100:.1f}%"


def render_html_report(
    run_payload: dict,
    out_path: str | Path = "out/report.html",
    calibration: Optional[dict] = None,
    model_card: Optional[dict] = None,
    three_arm: Optional[dict] = None,
) -> Path:
    summary = run_payload.get("summary", {})
    results = run_payload.get("results", [])
    rows_html = []
    for r in sorted(results, key=lambda x: x.get("triage_score", 0), reverse=True)[:40]:
        clip = r.get("clip", {})
        spec = r.get("spectral") or {}
        pros = r.get("prosody") or {}
        bucket = html.escape(str(r.get("failure_bucket", "PASS")))
        ref = html.escape(str(clip.get("reference_text", ""))[:120])
        hyp = html.escape(str((r.get("transcription") or {}).get("text", ""))[:120])
        reason = html.escape("; ".join(r.get("reasons", [])[:2]))
        badge_cls = "bad" if bucket in ("ACOUSTIC_FAIL", "SYSTEM_FAULT", "LINGUISTIC_DOMAIN_FAIL", "PROSODY_FLIP") else "ok"
        snr = spec.get("snr_est_db")
        snr_s = f"{snr:.1f} dB" if isinstance(snr, (int, float)) else "—"
        hf = spec.get("high_freq_ratio")
        hf_s = f"{hf * 100:.1f}%" if isinstance(hf, (int, float)) else "—"
        slope = pros.get("f0_terminal_slope_st_s")
        slope_s = f"{slope:+.2f} st/s" if isinstance(slope, (int, float)) else "—"
        wer_cell = f"{_fmt_pct(r.get('fair_wer'))} <span class='muted'>({_fmt_pct(r.get('vanilla_wer'))})</span>"
        hyp_line = f"<div class='sub'><strong>ASR:</strong> {hyp}</div>" if hyp else ""
        ev_src = r.get("prosody_evidence_source")
        ev_tag = f" <span class='muted'>[{html.escape(str(ev_src))}]</span>" if ev_src else ""
        rows_html.append(
            f"<tr><td class='mono'>{html.escape(str(clip.get('id', '')))}</td>"
            f"<td><span class='badge {badge_cls}'>{bucket}</span>{ev_tag}</td>"
            f"<td class='mono'>{wer_cell}</td>"
            f"<td class='mono'>{snr_s}</td>"
            f"<td class='mono'>{hf_s}</td>"
            f"<td class='mono'>{slope_s}</td>"
            f"<td class='mono'>{float(r.get('triage_score', 0)):.2f}</td>"
            f"<td>{ref}{hyp_line}<div class='sub'>{reason}</div></td></tr>"
        )

    cal_block = ""
    if calibration:
        cal_block = (
            f"<div class='card'><h3>Evaluator Meta-Calibration ({calibration.get('n_controls', 0)} traps)</h3>"
            f"<p class='big'>{calibration.get('auc_vaanieval', 0):.3f} <span class='muted'>AUC vs Vanilla WER {calibration.get('auc_vanilla_wer', 0):.3f}</span></p>"
            f"<p class='sub'>ΔAUC = +{calibration.get('delta_auc', {}).get('delta', 0):.3f} · Cohen's κ = {calibration.get('kappa_vaanieval', 0):.3f} (Vanilla κ = {calibration.get('kappa_vanilla_wer', 0):.3f})</p></div>"
        )

    mc_block = ""
    if model_card and model_card.get("prosody_ablation", {}).get("available"):
        pa = model_card["prosody_ablation"]
        m = pa["models"]
        mc_block = (
            f"<div class='card'><h3>Real '?' vs '.' Prosody Ablation (n={pa['n']}, n_eff={pa['n_eff']})</h3>"
            f"<p class='big'>{m['fusion']['auc']:.3f} <span class='muted'>Fusion AUC (Text {m['text_only']['auc']:.3f} · F0 {m['fourier_f0_only']['auc']:.3f})</span></p>"
            f"<p class='sub'>StratifiedGroupKFold by speaker/recording · Zero synthetic noise</p></div>"
        )

    ab_block = ""
    if three_arm and three_arm.get("arm_a_default") and three_arm.get("arm_c_vaanieval_autofix"):
        a = three_arm["arm_a_default"]
        c = three_arm["arm_c_vaanieval_autofix"]
        ab_block = (
            f"<div class='card'><h3>3-Arm Auto-Fix Ablation (n={three_arm.get('n_clips', 0)})</h3>"
            f"<p class='big'>{_fmt_pct(c.get('mean_fair_wer'))} <span class='muted'>vs Default {_fmt_pct(a.get('mean_fair_wer'))} Fair WER</span></p>"
            f"<p class='sub'>Domain keyterms + codemix mode on real MUCS Hinglish · p = {three_arm.get('paired_tests', {}).get('arm_c_vs_arm_a', {}).get('p_value', '—')}</p></div>"
        )

    fr = summary.get("failure_rate", {})
    fr_ci = (
        f" [{_fmt_pct(fr.get('ci_low'))}–{_fmt_pct(fr.get('ci_high'))}, {html.escape(str(fr.get('method', 'ci')))}]"
        if isinstance(fr.get("ci_low"), (int, float)) and isinstance(fr.get("ci_high"), (int, float))
        else ""
    )

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VaaniEval Report</title><style>
body{{margin:0;background:#101114;color:#f0f2f5;font-family:Inter,system-ui,-apple-system,sans-serif;line-height:1.5;padding:32px}}
.wrap{{max-width:1240px;margin:0 auto}}.mono{{font-family:'JetBrains Mono',ui-monospace,monospace;font-size:12px}}
.hdr{{display:flex;align-items:center;gap:12px;margin-bottom:6px}}
h1{{margin:0;font-size:22px;letter-spacing:-.02em;font-weight:600}}.muted{{color:#8b949e;font-size:12px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin:20px 0}}
.card{{background:#16181d;border:1px solid #262930;border-radius:10px;padding:16px}}
.card h3{{margin:0 0 8px;font-size:11px;color:#8b949e;text-transform:uppercase;letter-spacing:.06em;font-weight:600}}
.big{{font-size:24px;font-weight:600;margin:0;font-variant-numeric:tabular-nums}}.sub{{font-size:12px;color:#8b949e;margin-top:4px}}
table{{width:100%;border-collapse:collapse;background:#16181d;border:1px solid #262930;border-radius:10px;overflow:hidden}}
th,td{{padding:10px 12px;border-bottom:1px solid #262930;text-align:left;vertical-align:top;font-size:13px}}
th{{background:#1b1e24;color:#8b949e;font-size:11px;text-transform:uppercase;letter-spacing:.05em}}
.badge{{padding:2px 8px;border-radius:6px;font-size:11px;font-family:monospace;font-weight:500}}
.badge.ok{{background:#0f2e22;color:#3fb950}}.badge.bad{{background:#3b1417;color:#f85149}}
</style></head><body><div class="wrap">
<div class="hdr">{_LOGO_SVG}<h1>VaaniEval — Voice QA &amp; Auto-Fix Report</h1></div>
<div class="muted">Real Indian audio analyzed · n={summary.get('n', 0)} clips · n_eff={summary.get('n_eff', 0)} · {summary.get('n_groups', 0)} speaker/session groups · ICC={summary.get('estimated_icc', '—')}</div>
<div class="grid">{cal_block}{mc_block}{ab_block}
<div class="card"><h3>Acoustic Summary</h3><p class="big">~{summary.get('acoustic_summary', {}).get('median_snr_db', '—')} dB <span class="muted">median SNR (proxy est.)</span></p>
<p class="sub">50 Hz hum flags: {summary.get('acoustic_summary', {}).get('hum_detected_count', 0)} clips · Failure rate: {_fmt_pct(fr.get('rate'))}{fr_ci}</p></div></div>
<h3>Priority Triage Queue (Top 40)</h3>
<table><thead><tr><th>Clip ID</th><th>Bucket</th><th>Fair WER (Raw)</th><th>SNR</th><th>&gt;3.4 kHz</th><th>F0 Slope</th><th>Risk</th><th>Transcript &amp; Diagnosis</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table></div></body></html>"""

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
