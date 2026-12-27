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
  const W = 380;
  const H = 236;
  const padL = 38;
  const padR = 14;
  const padT = 14;
  const padB = 34;
  const sx = (x: number) => padL + x * (W - padL - padR);
  const sy = (y: number) => H - padB - y * (H - padT - padB);
  const toPath = (pts: { fpr: number; tpr: number }[]) =>
    pts.map((p, i) => `${i === 0 ? "M" : "L"} ${sx(p.fpr).toFixed(1)} ${sy(p.tpr).toFixed(1)}`).join(" ");

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg" role="img" aria-label="ROC curve comparing VaaniEval and Vanilla WER">
      <rect x={padL} y={padT} width={W - padL - padR} height={H - padT - padB} fill="#FFFFFF" stroke="#DDD7CB" />
      {[0.25, 0.5, 0.75].map((g) => (
        <React.Fragment key={g}>
          <line x1={sx(0)} y1={sy(g)} x2={sx(1)} y2={sy(g)} stroke="#EFECE5" />
          <line x1={sx(g)} y1={sy(0)} x2={sx(g)} y2={sy(1)} stroke="#EFECE5" />
        </React.Fragment>
      ))}
      <line x1={sx(0)} y1={sy(0)} x2={sx(1)} y2={sy(1)} stroke="#C9C2B3" strokeDasharray="3 4" strokeWidth="1" />
      {vanilla.length > 1 && <path d={toPath(vanilla)} fill="none" stroke="#8C857A" strokeWidth="1.8" strokeDasharray="5 3" />}
      {vaanieval.length > 1 && <path d={toPath(vaanieval)} fill="none" stroke="#C2410C" strokeWidth="2.4" />}

      <text x={padL - 7} y={sy(1) + 4} fill="#847F75" fontSize="9.5" textAnchor="end" fontFamily="IBM Plex Mono, monospace">
        1.0
      </text>
      <text x={padL - 7} y={sy(0.5) + 4} fill="#847F75" fontSize="9.5" textAnchor="end" fontFamily="IBM Plex Mono, monospace">
        0.5
      </text>
      <text x={padL - 7} y={sy(0) + 3} fill="#847F75" fontSize="9.5" textAnchor="end" fontFamily="IBM Plex Mono, monospace">
        0
      </text>
      <text x={sx(0)} y={H - 18} fill="#847F75" fontSize="9.5" textAnchor="start" fontFamily="IBM Plex Mono, monospace">
        0
      </text>
      <text x={sx(1)} y={H - 18} fill="#847F75" fontSize="9.5" textAnchor="end" fontFamily="IBM Plex Mono, monospace">
        1.0
      </text>
      <text x={sx(0.5)} y={H - 5} fill="#5E5A52" fontSize="10" textAnchor="middle" fontFamily="DM Sans, sans-serif">
        False positive rate (valid Hinglish flagged)
      </text>
      <text
        x={11}
        y={sy(0.5)}
        fill="#5E5A52"
        fontSize="10"
        textAnchor="middle"
        fontFamily="DM Sans, sans-serif"
        transform={`rotate(-90 11 ${sy(0.5)})`}
      >
        True positive rate
      </text>

      <g transform={`translate(${sx(0.47)}, ${sy(0.29)})`}>
        <rect width="166" height="44" rx="4" fill="#FBF9F5" stroke="#E2DDD2" />
        <line x1="10" y1="15" x2="26" y2="15" stroke="#C2410C" strokeWidth="2.4" />
        <text x="33" y="18" fill="#161513" fontSize="10" fontFamily="IBM Plex Mono, monospace">
          VaaniEval · {aucVaani.toFixed(3)}
        </text>
        <line x1="10" y1="31" x2="26" y2="31" stroke="#8C857A" strokeWidth="1.8" strokeDasharray="4 2" />
        <text x="33" y="34" fill="#5E5A52" fontSize="10" fontFamily="IBM Plex Mono, monospace">
          Vanilla WER · {aucVanilla.toFixed(3)}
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
  const W = 340;
  const H = 138;
  const padL = 34;
  const padR = 12;
  const padT = 24;
  const padB = 22;

  if (!contourSt.length) {
    return (
      <div className="mono empty-mini">
        Unvoiced or too noisy for F0 contour extraction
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
  const color = isQuestion ? "#1E40AF" : "#166534";

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg">
      <text x={padL} y={13} fill="#5E5A52" fontSize="9.5" fontFamily="IBM Plex Mono, monospace">
        F0 pitch contour (semitones vs speaker median)
      </text>
      <rect x={padL} y={padT} width={W - padL - padR} height={H - padT - padB} fill="#FBF9F5" stroke="#E2DDD2" rx="3" />
      <line x1={padL} y1={sy(0)} x2={W - padR} y2={sy(0)} stroke="#CFC8B9" strokeDasharray="3 3" />
      <text x={padL - 5} y={sy(0) + 3} fill="#847F75" fontSize="9" textAnchor="end" fontFamily="IBM Plex Mono, monospace">
        0st
      </text>
      <path d={d} fill="none" stroke={color} strokeWidth="2.1" strokeLinecap="round" strokeLinejoin="round" />
      <text x={padL} y={H - 5} fill="#847F75" fontSize="9" fontFamily="IBM Plex Mono, monospace">
        {minT.toFixed(2)}s
      </text>
      <text x={W - padR} y={H - 5} fill="#847F75" fontSize="9" textAnchor="end" fontFamily="IBM Plex Mono, monospace">
        {maxT.toFixed(2)}s
      </text>
    </svg>
  );
}

export function PsdMiniChart({ freqs, db }: { freqs: number[]; db: number[] }) {
  const W = 340;
  const H = 116;
  const padL = 28;
  const padR = 12;
  const padT = 12;
  const padB = 22;
  if (!freqs.length || !db.length) return null;
  const maxF = Math.max(...freqs, 4000);
  const minD = Math.min(...db) - 2;
  const maxD = Math.max(...db) + 2;
  const sx = (f: number) => padL + (f / maxF) * (W - padL - padR);
  const sy = (v: number) => H - padB - ((v - minD) / Math.max(1, maxD - minD)) * (H - padT - padB);
  const line = freqs.map((f, i) => `${i === 0 ? "M" : "L"} ${sx(f).toFixed(1)} ${sy(db[i]).toFixed(1)}`).join(" ");
  const area = `${line} L ${sx(freqs[freqs.length - 1]).toFixed(1)} ${H - padB} L ${sx(freqs[0]).toFixed(1)} ${H - padB} Z`;

  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart-svg">
      <rect x={padL} y={padT} width={W - padL - padR} height={H - padT - padB} fill="#FBF9F5" stroke="#E2DDD2" rx="3" />
      <line x1={sx(300)} y1={padT} x2={sx(300)} y2={H - padB} stroke="#C2410C" strokeDasharray="2 3" opacity="0.45" />
      <line x1={sx(3400)} y1={padT} x2={sx(3400)} y2={H - padB} stroke="#C2410C" strokeDasharray="2 3" opacity="0.45" />
      <path d={area} fill="rgba(22,21,19,0.06)" />
      <path d={line} fill="none" stroke="#161513" strokeWidth="1.5" />
      <text x={sx(300) + 3} y={padT + 9} fill="#847F75" fontSize="8" fontFamily="IBM Plex Mono, monospace">
        300Hz
      </text>
      <text x={sx(3400) + 3} y={padT + 9} fill="#847F75" fontSize="8" fontFamily="IBM Plex Mono, monospace">
        3.4kHz
      </text>
      <text x={W / 2} y={H - 5} fill="#847F75" fontSize="9" textAnchor="middle" fontFamily="IBM Plex Mono, monospace">
        Welch power spectral density (Hz)
      </text>
    </svg>
  );
}
