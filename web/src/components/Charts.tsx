import React from "react";

export function RocChart({
  vanilla,
  vaanieval,
  aucVanilla,
  aucVaani,
}: {
  vanilla: { fpr: number; tpr: number }[];
  vaanieval: { fpr: number; tpr: number }[];
  aucVanilla: number;
  aucVaani: number;
}) {
  const W = 320;
  const H = 220;
  const pad = 28;
  const sx = (x: number) => pad + x * (W - pad * 1.4);
  const sy = (y: number) => H - pad - y * (H - pad * 1.4);
  const toPath = (pts: { fpr: number; tpr: number }[]) =>
    pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.fpr).toFixed(1)} ${sy(p.tpr).toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
      <rect x={pad} y={pad * 0.4} width={W - pad * 1.4} height={H - pad * 1.4} fill="#0a0c10" stroke="#1e2330" />
      {[0.25, 0.5, 0.75].map((g) => (
        <React.Fragment key={g}>
          <line x1={sx(0)} y1={sy(g)} x2={sx(1)} y2={sy(g)} stroke="#181c26" strokeDasharray="3 3" />
          <line x1={sx(g)} y1={sy(0)} x2={sx(g)} y2={sy(1)} stroke="#181c26" strokeDasharray="3 3" />
        </React.Fragment>
      ))}
      <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="#334155" strokeDasharray="4 4" strokeWidth="1" />
      {vanilla.length > 1 && <path d={toPath(vanilla)} fill="none" stroke="#f59e0b" strokeWidth="2" />}
      {vaanieval.length > 1 && <path d={toPath(vaanieval)} fill="none" stroke="#3b82f6" strokeWidth="2.4" />}
      <text x={sx(0.5)} y={H - 6} fill="#8b94a7" fontSize="10" textAnchor="middle">
        False Positive Rate (Valid Hinglish flagged)
      </text>
      <text
        x={10}
        y={sy(0.5)}
        fill="#8b94a7"
        fontSize="10"
        textAnchor="middle"
        transform={`rotate(-90 10 ${sy(0.5)})`}
      >
        True Positive Rate
      </text>
      <g transform={`translate(${sx(0.45)}, ${sy(0.24)})`}>
        <rect width="144" height="40" rx="6" fill="#0d111a" stroke="#1e2330" />
        <line x1="8" y1="13" x2="22" y2="13" stroke="#3b82f6" strokeWidth="2.4" />
        <text x="28" y="16" fill="#f3f5f8" fontSize="10" fontFamily="JetBrains Mono, monospace">
          VaaniEval {aucVaani.toFixed(3)}
        </text>
        <line x1="8" y1="29" x2="22" y2="29" stroke="#f59e0b" strokeWidth="2" />
        <text x="28" y="32" fill="#cbd5e1" fontSize="10" fontFamily="JetBrains Mono, monospace">
          Vanilla WER {aucVanilla.toFixed(3)}
        </text>
      </g>
    </svg>
  );
}

export function F0ContourChart({
  times,
  contourSt,
  isQuestion,
}: {
  times: number[];
  contourSt: number[];
  isQuestion: boolean | null;
}) {
  const W = 320;
  const H = 128;
  const padL = 34;
  const padR = 12;
  const padT = 16;
  const padB = 22;

  if (!contourSt.length) {
    return (
      <div className="mono" style={{ padding: 20, textAlign: "center", color: "#5b6477", fontSize: 12 }}>
        Unvoiced / too noisy for F0 contour
      </div>
    );
  }

  const minT = Math.min(...times);
  const maxT = Math.max(...times, minT + 0.1);
  const minY = Math.min(-6, ...contourSt) - 1;
  const maxY = Math.max(6, ...contourSt) + 1;
  const sx = (t: number) => padL + ((t - minT) / (maxT - minT)) * (W - padL - padR);
  const sy = (v: number) => H - padB - ((v - minY) / (maxY - minY)) * (H - padT - padB);
  const d = contourSt.map((v, i) => `${i === 0 ? "M" : "L"} ${sx(times[i] ?? minT).toFixed(1)} ${sy(v).toFixed(1)}`).join(" ");
  const color = isQuestion ? "#38bdf8" : "#10b981";

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
      <rect x={padL} y={padT} width={W - padL - padR} height={H - padT - padB} fill="#080a0f" stroke="#1e2330" rx="4" />
      <line x1={padL} y1={sy(0)} x2={W - padR} y2={sy(0)} stroke="#334155" strokeDasharray="3 3" />
      <text x={padL - 5} y={sy(0) + 3} fill="#64748b" fontSize="9" textAnchor="end" fontFamily="monospace">
        0st
      </text>
      <path d={d} fill="none" stroke={color} strokeWidth="2.2" strokeLinecap="round" strokeLinejoin="round" />
      <text x={padL} y={H - 5} fill="#64748b" fontSize="9" fontFamily="monospace">
        {minT.toFixed(2)}s
      </text>
      <text x={W - padR} y={H - 5} fill="#64748b" fontSize="9" textAnchor="end" fontFamily="monospace">
        {maxT.toFixed(2)}s (end)
      </text>
      <text x={padL + 6} y={padT + 11} fill={color} fontSize="9.5" fontFamily="monospace">
        Speaker-normalized F0 (semitones vs median)
      </text>
    </svg>
  );
}

export function PsdMiniChart({ freqs, db }: { freqs: number[]; db: number[] }) {
  const W = 320;
  const H = 112;
  const padL = 28;
  const padR = 10;
  const padT = 10;
  const padB = 20;
  if (!freqs.length || !db.length) return null;
  const maxF = Math.max(...freqs, 4000);
  const minD = Math.min(...db) - 2;
  const maxD = Math.max(...db) + 2;
  const sx = (f: number) => padL + (f / maxF) * (W - padL - padR);
  const sy = (v: number) => H - padB - ((v - minD) / Math.max(1, maxD - minD)) * (H - padT - padB);
  const line = freqs.map((f, i) => `${i === 0 ? "M" : "L"} ${sx(f).toFixed(1)} ${sy(db[i]).toFixed(1)}`).join(" ");
  const area = `${line} L ${sx(freqs[freqs.length - 1]).toFixed(1)} ${H - padB} L ${sx(freqs[0]).toFixed(1)} ${H - padB} Z`;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} style={{ width: "100%", height: "auto", display: "block" }}>
      <rect x={padL} y={padT} width={W - padL - padR} height={H - padT - padB} fill="#080a0f" stroke="#1e2330" rx="4" />
      <line x1={sx(300)} y1={padT} x2={sx(300)} y2={H - padB} stroke="#38bdf8" strokeDasharray="2 3" opacity="0.55" />
      <line x1={sx(3400)} y1={padT} x2={sx(3400)} y2={H - padB} stroke="#38bdf8" strokeDasharray="2 3" opacity="0.55" />
      <path d={area} fill="rgba(59,130,246,0.16)" />
      <path d={line} fill="none" stroke="#60a5fa" strokeWidth="1.6" />
      <text x={sx(300) + 3} y={padT + 9} fill="#7dd3fc" fontSize="8" fontFamily="monospace">
        300Hz
      </text>
      <text x={sx(3400) + 3} y={padT + 9} fill="#7dd3fc" fontSize="8" fontFamily="monospace">
        3.4kHz
      </text>
      <text x={W / 2} y={H - 4} fill="#64748b" fontSize="9" textAnchor="middle" fontFamily="monospace">
        Welch Power Spectral Density (Hz)
      </text>
    </svg>
  );
}
