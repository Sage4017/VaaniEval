"""Self-contained single-file dark-editorial HTML report generator."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Optional


def render_html_report(
    run_payload: dict,
    out_path: str | Path = "out/report.html",
    calibration: Optional[dict] = None,
    model_card: Optional[dict] = None,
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
        reason = html.escape("; ".join(r.get("reasons", [])[:2]))
        badge_cls = "bad" if bucket in ("ACOUSTIC_FAIL", "SYSTEM_FAULT", "LINGUISTIC_DOMAIN_FAIL", "PROSODY_FLIP") else "ok"
        rows_html.append(
            f"<tr><td class='mono'>{html.escape(clip.get('id',''))}</td>"
            f"<td><span class='badge {badge_cls}'>{bucket}</span></td>"
            f"<td class='mono'>{spec.get('snr_est_db','–')} dB</td>"
            f"<td class='mono'>{(spec.get('high_freq_ratio',0)*100):.1f}%</td>"
            f"<td class='mono'>{pros.get('f0_terminal_slope_st_s','–')} st/s</td>"
            f"<td class='mono'>{r.get('triage_score',0):.2f}</td>"
            f"<td>{ref}<div class='sub'>{reason}</div></td></tr>"
        )

    cal_block = ""
    if calibration:
        cal_block = (
            f"<div class='card'><h3>Evaluator Meta-Calibration ({calibration.get('n_controls',0)} traps)</h3>"
            f"<p class='big'>{calibration.get('auc_vaanieval',0):.3f} <span class='muted'>AUC vs Vanilla WER {calibration.get('auc_vanilla_wer',0):.3f}</span></p>"
            f"<p class='sub'>ΔAUC = +{calibration.get('delta_auc',{}).get('delta',0):.3f} · Cohen's κ = {calibration.get('kappa_vaanieval',0):.3f} (Vanilla κ = {calibration.get('kappa_vanilla_wer',0):.3f})</p></div>"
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

    doc = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>VaaniEval Report</title><style>
body{{margin:0;background:#0A0B0E;color:#F4F5F7;font-family:Inter,system-ui,sans-serif;line-height:1.5;padding:32px}}
.wrap{{max-width:1180px;margin:0 auto}}.mono{{font-family:'JetBrains Mono',ui-monospace,monospace;font-size:12px}}
h1{{margin:0 0 6px;font-size:24px;letter-spacing:-.02em}}.muted{{color:#94A3B8;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:14px;margin:20px 0}}
.card{{background:#111318;border:1px solid #1E222B;border-radius:10px;padding:16px}}
.card h3{{margin:0 0 8px;font-size:12px;color:#94A3B8;text-transform:uppercase;letter-spacing:.05em}}
.big{{font-size:26px;font-weight:600;margin:0}}.sub{{font-size:12px;color:#94A3B8;margin-top:4px}}
table{{width:100%;border-collapse:collapse;background:#111318;border:1px solid #1E222B;border-radius:10px;overflow:hidden}}
th,td{{padding:10px 12px;border-bottom:1px solid #1E222B;text-align:left;vertical-align:top;font-size:13px}}
th{{background:#151821;color:#94A3B8;font-size:11px;text-transform:uppercase;letter-spacing:.05em}}
.badge{{padding:2px 8px;border-radius:999px;font-size:11px;font-family:monospace}}
.badge.ok{{background:#064E3B;color:#6EE7B7}}.badge.bad{{background:#450A0A;color:#FCA5A5}}
</style></head><body><div class="wrap">
<h1>VaaniEval — Voice QA & Auto-Fix Report</h1>
<div class="muted">Real Indian audio analyzed · n={summary.get('n',0)} clips · n_eff={summary.get('n_eff',0)} · {summary.get('n_groups',0)} speaker/session groups</div>
<div class="grid">{cal_block}{mc_block}
<div class="card"><h3>Acoustic Summary</h3><p class="big">~{summary.get('acoustic_summary',{}).get('median_snr_db','–')} dB <span class="muted">median SNR</span></p>
<p class="sub">50 Hz hum flags: {summary.get('acoustic_summary',{}).get('hum_detected_count',0)} clips</p></div></div>
<h3>Priority Triage Queue (Top 40)</h3>
<table><thead><tr><th>Clip ID</th><th>Bucket</th><th>SNR</th><th>&gt;3.4 kHz</th><th>F0 Slope</th><th>Risk</th><th>Transcript & Diagnosis</th></tr></thead>
<tbody>{''.join(rows_html)}</tbody></table></div></body></html>"""

    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(doc, encoding="utf-8")
    return out
