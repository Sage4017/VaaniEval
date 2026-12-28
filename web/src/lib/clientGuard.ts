/**
 * Client-side browser acoustic risk guard for static demo mode (no backend required).
 *
 * Uses Web Audio API (AudioContext.decodeAudioData) to score uploaded or mic-recorded
 * audio locally in the browser using the same blind SNR (proxy), clipping, RMS,
 * silence-hallucination, and mid-sentence VAD cutoff checks as vaanieval/guard.py.
 *
 * Scope: Acoustic & conversational risk only — does not verify semantic transcript
 * correctness against a reference transcript.
 */

export interface ClientGuardResult {
  decision: {
    action: "PROCEED" | "CONFIRM" | "RETRY" | "ESCALATE";
    risk_score: number;
    latency_ms: number;
    reasons: string[];
    suggested_reply?: string;
  };
  audio_url: string;
  clip_ref: string;
  mode_label: string;
}

const REGIONAL_PROMPTS: Record<
  string,
  { RETRY: string; RETRY_CUTOFF: string; CONFIRM: string }
> = {
  "hi-IN": {
    RETRY: "Thoda shor aa raha hai, kya aap ek baar phir se bol sakte hain?",
    RETRY_CUTOFF:
      "Aapki aawaj beech mein kat gayi — kya aap aakhiri baat phir se bol sakte hain?",
    CONFIRM:
      "Just confirm kar raha hoon — kya maine aapko sahi suna? Ek baar confirm kar dijiye.",
  },
  "mr-IN": {
    RETRY: "Thoda aawaj yet aahe, krupya ekda parat sangal ka?",
    RETRY_CUTOFF:
      "Tumcha aawaj madhech katla — krupya shevatcha bhag parat sangal ka?",
    CONFIRM: "Khaatri kartoy — mi tumhala barobar aikla ka? Ekda confirm kara.",
  },
  "en-IN": {
    RETRY:
      "Sorry, there is some background noise — could you please repeat that once?",
    RETRY_CUTOFF:
      "It looks like your audio cut off mid-sentence — could you repeat the last part?",
    CONFIRM:
      "Just to confirm — did I hear you right? Could you please verify that once?",
  },
};

function percentile(values: number[], p: number): number {
  if (!values.length) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const idx = (p / 100) * (sorted.length - 1);
  const lo = Math.floor(idx);
  const hi = Math.ceil(idx);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (idx - lo);
}

function isRepetitionLoop(text: string): boolean {
  const toks = text
    .toLowerCase()
    .replace(/[^\p{L}\p{N}\s]/gu, " ")
    .split(/\s+/)
    .filter(Boolean);
  if (toks.length < 3) return false;
  let run = 1;
  for (let i = 1; i < toks.length; i++) {
    if (toks[i] === toks[i - 1]) {
      run++;
      const minRun = toks[i].length >= 4 ? 3 : 4;
      if (run >= minRun) return true;
    } else {
      run = 1;
    }
  }
  return false;
}

export async function scoreAudioInBrowser(
  file: Blob,
  opts: {
    filename?: string;
    text: string;
    language: string;
    costFn: number;
    costFp?: number;
  },
): Promise<ClientGuardResult> {
  const t0 = performance.now();
  const costFp = opts.costFp ?? 1;
  const tau = costFp / (costFp + Math.max(0.01, opts.costFn));
  const audioUrl = URL.createObjectURL(file);

  const AudioCtx =
    window.AudioContext ||
    (window as unknown as { webkitAudioContext: typeof AudioContext })
      .webkitAudioContext;
  if (!AudioCtx) {
    throw new Error("Web Audio API is not supported in this browser.");
  }

  const ctx = new AudioCtx();
  let audioBuffer: AudioBuffer;
  try {
    const arr = await file.arrayBuffer();
    audioBuffer = await ctx.decodeAudioData(arr);
  } finally {
    ctx.close().catch(() => {});
  }

  const sr = audioBuffer.sampleRate;
  const ch0 = audioBuffer.getChannelData(0);
  const n = ch0.length;
  if (n === 0) {
    throw new Error("Recorded/uploaded audio contains no samples.");
  }

  // Mix to mono Float64
  const mono = new Float32Array(n);
  if (audioBuffer.numberOfChannels > 1) {
    const inv = 1 / audioBuffer.numberOfChannels;
    for (let c = 0; c < audioBuffer.numberOfChannels; c++) {
      const ch = audioBuffer.getChannelData(c);
      for (let i = 0; i < n; i++) mono[i] += ch[i] * inv;
    }
  } else {
    mono.set(ch0);
  }

  // Remove DC offset, compute RMS & clipping ratio
  let sum = 0;
  for (let i = 0; i < n; i++) sum += mono[i];
  const mean = sum / n;

  let sqSum = 0;
  let clipped = 0;
  for (let i = 0; i < n; i++) {
    const v = mono[i] - mean;
    mono[i] = v;
    sqSum += v * v;
    if (Math.abs(v) >= 0.98) clipped++;
  }
  const rms = Math.sqrt(sqSum / n + 1e-18);
  const rmsDb = Math.max(-90, Math.min(0, 20 * Math.log10(Math.max(rms, 1e-9))));
  const clippingRatio = clipped / n;

  // Frame-level proxy blind SNR (P85 active / P15 noise floor)
  const frameLen = Math.max(128, Math.floor(0.025 * sr));
  const hop = Math.max(64, Math.floor(0.01 * sr));
  const energies: number[] = [];
  const rmsFrames: number[] = [];
  for (let start = 0; start + frameLen <= n; start += hop) {
    let e = 0;
    for (let j = 0; j < frameLen; j++) {
      const v = mono[start + j];
      e += v * v;
    }
    const meanE = e / frameLen + 1e-12;
    energies.push(meanE);
    rmsFrames.push(Math.sqrt(meanE));
  }

  let snrEstDb = rms < 1e-5 ? 0 : 15;
  let tailCutoffRatio = 0;
  if (energies.length >= 2) {
    const p15 = Math.max(percentile(energies, 15), 1e-12);
    const p85 = Math.max(percentile(energies, 85), 1e-12);
    snrEstDb = Math.max(-5, Math.min(50, 10 * Math.log10(p85 / p15)));

    const speechP85Rms = percentile(rmsFrames, 85);
    if (n >= Math.floor(0.4 * sr) && rmsDb >= -40 && speechP85Rms > 1e-4) {
      const tailN = Math.max(1, Math.floor(0.08 * sr));
      let tailSq = 0;
      for (let i = n - tailN; i < n; i++) tailSq += mono[i] * mono[i];
      const tailRms = Math.sqrt(tailSq / tailN + 1e-12);
      tailCutoffRatio = Math.min(2, tailRms / speechP85Rms);
    }
  }

  // Heuristic risk scoring (matches VaaniGuard._heuristic_risk)
  let risk = 0.1;
  const reasons: string[] = [];
  if (snrEstDb < 8) {
    risk += 0.42;
    reasons.push(`Noisy line (blind SNR proxy ~${snrEstDb.toFixed(1)} dB)`);
  } else if (snrEstDb < 14) {
    risk += 0.18;
    reasons.push(`Moderate noise (blind SNR proxy ~${snrEstDb.toFixed(1)} dB)`);
  }
  if (clippingRatio >= 0.005) {
    risk += 0.18;
    reasons.push(`Mic clipping (${(clippingRatio * 100).toFixed(2)}% samples)`);
  }
  risk = Math.max(0.01, Math.min(0.99, risk));

  const prompts = REGIONAL_PROMPTS[opts.language] ?? REGIONAL_PROMPTS["en-IN"];
  const silenceHalluc = rmsDb < -42 && opts.text.trim().length >= 3;
  const loopHalluc = isRepetitionLoop(opts.text);
  const vadCutoff = tailCutoffRatio >= 0.9 && rmsDb > -38;

  let action: "PROCEED" | "CONFIRM" | "RETRY" | "ESCALATE" = "PROCEED";
  let reply = "";
  let finalReasons = reasons;

  if (silenceHalluc || loopHalluc) {
    action = "RETRY";
    finalReasons = silenceHalluc
      ? [`Silence hallucination risk: near-silent audio (${rmsDb.toFixed(1)} dB) with non-empty text.`]
      : ["ASR repetition loop detected in transcript text."];
    reply = prompts.RETRY;
  } else if (vadCutoff) {
    action = "RETRY";
    finalReasons = [
      `Mid-sentence VAD cutoff detected (tail/speech RMS ratio ${tailCutoffRatio.toFixed(2)}).`,
    ];
    reply = prompts.RETRY_CUTOFF;
  } else if (risk >= Math.max(tau + 0.25, 0.55) || snrEstDb < 6 || clippingRatio >= 0.02) {
    action = "RETRY";
    if (!finalReasons.length) {
      finalReasons = [`High acoustic risk (${(risk * 100).toFixed(0)}%, SNR ~${snrEstDb.toFixed(1)} dB).`];
    }
    reply = prompts.RETRY;
  } else if (risk >= tau) {
    action = "CONFIRM";
    if (!finalReasons.length) {
      finalReasons = [
        `Borderline audio risk (${(risk * 100).toFixed(0)}% >= ${(tau * 100).toFixed(0)}% Bayes cutoff τ*).`,
      ];
    }
    reply = prompts.CONFIRM;
  } else {
    action = "PROCEED";
    finalReasons = [
      `Clean audio (blind SNR proxy ~${snrEstDb.toFixed(1)} dB, RMS ${rmsDb.toFixed(1)} dB, risk ${(risk * 100).toFixed(0)}%).`,
    ];
  }

  const elapsedMs = performance.now() - t0;
  return {
    decision: {
      action,
      risk_score: Number(risk.toFixed(4)),
      latency_ms: Number(elapsedMs.toFixed(2)),
      reasons: finalReasons,
      suggested_reply: reply || undefined,
    },
    audio_url: audioUrl,
    clip_ref: opts.filename || "mic_capture.webm",
    mode_label: "In-browser acoustic check (no backend upload)",
  };
}
