/**
 * Client-side Web Audio Fourier DSP + VaaniGuard + Beyond-WER Indic Scorer.
 * Enables live mic recording & file upload scoring directly on Vercel (zero backend required).
 */

export interface BrowserGuardDecision {
  action: "PROCEED" | "CONFIRM" | "RETRY" | "ESCALATE";
  risk_score: number;
  risk_threshold: number;
  question_prob: number;
  latency_ms: number;
  reasons: string[];
  suggested_reply: string;
  bucket_hint: string;
}

export interface BrowserPredictResult {
  decision: BrowserGuardDecision;
  spectral: {
    duration_s: number;
    rms_db: number;
    snr_est_db: number;
    low_freq_ratio: number;
    phone_band_ratio: number;
    high_freq_ratio: number;
    hum_50hz_zscore: number;
    clipping_ratio: number;
    tail_cutoff_ratio: number;
  };
  psd_freqs_hz: number[];
  psd_db: number[];
  audio_url: string;
  engine: "browser-web-audio";
}

const PROMPTS: Record<
  string,
  { RETRY: string; RETRY_CUTOFF: string; CONFIRM: string; CONFIRM_PROSODY: string; ESCALATE: string }
> = {
  "hi-IN": {
    RETRY: "Thoda shor aa raha hai, kya aap ek baar phir se bol sakte hain?",
    RETRY_CUTOFF: "Aapki aawaj beech mein kat gayi — kya aap aakhiri baat phir se bol sakte hain?",
    CONFIRM: "Just confirm kar raha hoon — kya maine aapko sahi suna? Ek baar confirm kar dijiye.",
    CONFIRM_PROSODY: "Just confirm kar raha hoon — kya aap ye pooch rahe hain ya confirm kar rahe hain?",
    ESCALATE: "Main aapko abhi ek team member se connect kar raha hoon.",
  },
  "mr-IN": {
    RETRY: "Thoda aawaj yet aahe, krupya ekda parat sangal ka?",
    RETRY_CUTOFF: "Tumcha aawaj madhech katla — krupya shevatcha bhag parat sangal ka?",
    CONFIRM: "Khaatri kartoy — mi tumhala barobar aikla ka? Ekda confirm kara.",
    CONFIRM_PROSODY: "Khaatri kartoy — tumhi he vichartay ki confirm kartay?",
    ESCALATE: "Mi tumhala aata team member sobat jodat aahe.",
  },
  "en-IN": {
    RETRY: "Sorry, there is some background noise — could you please repeat that once?",
    RETRY_CUTOFF: "It looks like your audio cut off mid-sentence — could you repeat the last part?",
    CONFIRM: "Just to confirm — did I hear you right? Could you please verify that once?",
    CONFIRM_PROSODY: "Just to be sure, were you asking a question or confirming that?",
    ESCALATE: "Let me connect you to a team member right away.",
  },
};

function fftRadix2(re: Float64Array, im: Float64Array): void {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len;
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      for (let j = 0; j < len >> 1; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + (len >> 1)] * wRe - im[i + j + (len >> 1)] * wIm;
        const vIm = re[i + j + (len >> 1)] * wIm + im[i + j + (len >> 1)] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + (len >> 1)] = uRe - vRe;
        im[i + j + (len >> 1)] = uIm - vIm;
        const nRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nRe;
      }
    }
  }
}

function percentile(sorted: number[], p: number): number {
  if (!sorted.length) return 0;
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * (sorted.length - 1))));
  return sorted[idx];
}

function downsampleTo16k(samples: Float32Array, srcSr: number): Float32Array {
  const targetSr = 16000;
  if (srcSr === targetSr) return samples;
  const ratio = srcSr / targetSr;
  const outLen = Math.max(1, Math.floor(samples.length / ratio));
  const out = new Float32Array(outLen);
  for (let i = 0; i < outLen; i++) {
    const pos = i * ratio;
    const idx = Math.floor(pos);
    const frac = pos - idx;
    const s0 = samples[idx] ?? 0;
    const s1 = samples[Math.min(samples.length - 1, idx + 1)] ?? s0;
    out[i] = s0 + (s1 - s0) * frac;
  }
  return out;
}

function estimateAutocorrF0(frame: Float32Array, sr: number): number {
  const minLag = Math.floor(sr / 380);
  const maxLag = Math.min(frame.length - 2, Math.floor(sr / 75));
  let bestLag = 0;
  let bestCorr = 0;
  let energy = 0;
  for (let i = 0; i < frame.length; i++) energy += frame[i] * frame[i];
  if (energy < 1e-6) return 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    let c = 0;
    for (let i = 0; i < frame.length - lag; i++) c += frame[i] * frame[i + lag];
    const norm = c / energy;
    if (norm > bestCorr) {
      bestCorr = norm;
      bestLag = lag;
    }
  }
  return bestCorr >= 0.35 && bestLag > 0 ? sr / bestLag : 0;
}

export async function analyzeAudioFileInBrowser(
  file: File,
  opts: { text: string; prevTurn: string; language: string; costFn: number }
): Promise<BrowserPredictResult> {
  const AudioCtx = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  const ctx = new AudioCtx();
  try {
    const arrBuf = await file.arrayBuffer();
    const audioBuf = await ctx.decodeAudioData(arrBuf.slice(0));
    const t0 = performance.now();

    // Mix down to mono and resample to 16 kHz
    const ch0 = audioBuf.getChannelData(0);
    const mono = new Float32Array(ch0.length);
    if (audioBuf.numberOfChannels > 1) {
      const ch1 = audioBuf.getChannelData(1);
      for (let i = 0; i < ch0.length; i++) mono[i] = 0.5 * (ch0[i] + ch1[i]);
    } else {
      mono.set(ch0);
    }
    const y = downsampleTo16k(mono, audioBuf.sampleRate);
    const sr = 16000;
    const duration_s = y.length / sr;

    // Remove DC + compute RMS & clipping
    let mean = 0;
    for (let i = 0; i < y.length; i++) mean += y[i];
    mean /= Math.max(1, y.length);
    let sumSq = 0;
    let clipped = 0;
    for (let i = 0; i < y.length; i++) {
      const v = y[i] - mean;
      y[i] = v;
      sumSq += v * v;
      if (Math.abs(v) >= 0.98) clipped++;
    }
    const rms = Math.sqrt(sumSq / Math.max(1, y.length) + 1e-12);
    const rms_db = Math.max(-90, Math.min(0, 20 * Math.log10(Math.max(rms, 1e-9))));
    const clipping_ratio = clipped / Math.max(1, y.length);

    // Frame energies -> Blind SNR (P85 / P15) & VAD tail cutoff
    const fLen = 400; // 25 ms
    const hop = 160; // 10 ms
    const frameRms: number[] = [];
    for (let i = 0; i + fLen <= y.length; i += hop) {
      let e = 0;
      for (let j = 0; j < fLen; j++) e += y[i + j] * y[i + j];
      frameRms.push(Math.sqrt(e / fLen + 1e-12));
    }
    const sortedRms = [...frameRms].sort((a, b) => a - b);
    const p15 = percentile(sortedRms, 15);
    const p85 = percentile(sortedRms, 85);
    const snr_est_db = Math.max(-5, Math.min(50, 20 * Math.log10(Math.max(p85, 1e-6) / Math.max(p15, 1e-6))));

    let tail_cutoff_ratio = 0;
    if (duration_s >= 0.4 && rms_db > -40 && p85 > 1e-4) {
      const tailN = Math.min(y.length, Math.floor(0.08 * sr));
      let te = 0;
      for (let i = y.length - tailN; i < y.length; i++) te += y[i] * y[i];
      tail_cutoff_ratio = Math.min(2.0, Math.sqrt(te / tailN + 1e-12) / p85);
    }

    // Welch averaged Hann periodogram (N=2048 -> 7.8 Hz/bin)
    const N = 2048;
    const halfN = N >> 1;
    const psd = new Float64Array(halfN + 1);
    const hann = new Float64Array(N);
    for (let i = 0; i < N; i++) hann[i] = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (N - 1)));
    const step = N >> 1;
    let nSeg = 0;
    const re = new Float64Array(N);
    const im = new Float64Array(N);
    for (let start = 0; start + N <= y.length || nSeg === 0; start += step) {
      re.fill(0);
      im.fill(0);
      for (let i = 0; i < N && start + i < y.length; i++) re[i] = y[start + i] * hann[i];
      fftRadix2(re, im);
      for (let k = 0; k <= halfN; k++) psd[k] += re[k] * re[k] + im[k] * im[k];
      nSeg++;
      if (start + N >= y.length || nSeg >= 48) break;
    }
    let totalE = 1e-18;
    let lowE = 0;
    let phoneE = 0;
    let highE = 0;
    const df = sr / N;
    for (let k = 1; k <= halfN; k++) {
      const pVal = psd[k] / Math.max(1, nSeg);
      psd[k] = pVal;
      const hz = k * df;
      totalE += pVal;
      if (hz < 300) lowE += pVal;
      else if (hz <= 3400) phoneE += pVal;
      else highE += pVal;
    }
    const low_freq_ratio = lowE / totalE;
    const phone_band_ratio = phoneE / totalE;
    const high_freq_ratio = highE / totalE;

    // 50/100/150 Hz Indian mains hum MAD z-score
    let hum_50hz_zscore = 0;
    const logPsd = Array.from(psd, (v) => 10 * Math.log10(Math.max(v, 1e-18)));
    for (const targetHz of [50, 100, 150]) {
      let peakDb = -180;
      const bg: number[] = [];
      for (let k = 1; k <= halfN; k++) {
        const hz = k * df;
        const dist = Math.abs(hz - targetHz);
        if (dist <= 8) peakDb = Math.max(peakDb, logPsd[k]);
        else if (dist >= 16 && dist <= 65) bg.push(logPsd[k]);
      }
      if (bg.length >= 3) {
        bg.sort((a, b) => a - b);
        const med = percentile(bg, 50);
        const absDev = bg.map((x) => Math.abs(x - med)).sort((a, b) => a - b);
        const sigma = Math.max(1.4826 * percentile(absDev, 50), 1.5);
        hum_50hz_zscore = Math.max(hum_50hz_zscore, (peakDb - med) / sigma);
      }
    }
    hum_50hz_zscore = Math.min(30, Math.max(0, hum_50hz_zscore));

    // Compact 64-point Welch PSD curve (30..8000 Hz)
    const psd_freqs_hz: number[] = [];
    const psd_db: number[] = [];
    const kMin = Math.max(1, Math.ceil(30 / df));
    const kMax = halfN;
    for (let i = 0; i < 64; i++) {
      const k = Math.round(kMin + (i / 63) * (kMax - kMin));
      psd_freqs_hz.push(Math.round(k * df));
      psd_db.push(Number(logPsd[k].toFixed(2)));
    }

    // Speaker-normalized terminal F0 slope over final 1.0s
    const tailLen = Math.min(y.length, sr);
    const tailStart = y.length - tailLen;
    const f0Vals: number[] = [];
    for (let pos = tailStart; pos + 640 <= y.length; pos += 320) {
      const f0 = estimateAutocorrF0(y.subarray(pos, pos + 640), sr);
      if (f0 > 0) f0Vals.push(f0);
    }
    let f0Slope = 0;
    if (f0Vals.length >= 3) {
      const first = f0Vals[0];
      const last = f0Vals[f0Vals.length - 1];
      f0Slope = 12 * Math.log2(last / first);
    }
    const qMarker = /\b(kya|kyun|kab|kaise|kaun|kahan|where|when|why|what|how|approved|confirm)\b/i.test(opts.text);
    const logit = -1.1 + 0.35 * f0Slope + (qMarker ? 1.4 : 0) + (opts.text.includes("?") ? 1.6 : 0);
    const question_prob = 1 / (1 + Math.exp(-Math.max(-6, Math.min(6, logit))));

    // VaaniGuard decision (mirrors guard.py including 8 kHz PSTN calibration, VAD cutoff, & silence loop)
    const narrowbandPstn =
      high_freq_ratio < 0.0025 &&
      low_freq_ratio + phone_band_ratio >= 0.99 &&
      snr_est_db >= 18.0 &&
      hum_50hz_zscore < 4.0 &&
      clipping_ratio < 0.005;

    let prob = narrowbandPstn ? 0.08 : 0.1;
    const reasons: string[] = [];
    if (snr_est_db < 8) {
      prob += 0.42;
      reasons.push(`Noisy line (blind SNR ~${snr_est_db.toFixed(1)} dB).`);
    } else if (snr_est_db < 14) {
      prob += 0.18;
      reasons.push(`Moderate noise (blind SNR ~${snr_est_db.toFixed(1)} dB).`);
    }
    if (!narrowbandPstn && high_freq_ratio < 0.002) {
      prob += 0.25;
      reasons.push(`Muffled >3.4 kHz consonant band (${(high_freq_ratio * 100).toFixed(2)}%).`);
    }
    if (hum_50hz_zscore >= 4.0) {
      prob += 0.16;
      reasons.push(`50 Hz Indian mains/fan hum (z=${hum_50hz_zscore.toFixed(1)}).`);
    }
    if (clipping_ratio >= 0.005) {
      prob += 0.18;
      reasons.push(`Mic clipping (${(clipping_ratio * 100).toFixed(2)}% samples).`);
    }
    prob = Math.max(0.01, Math.min(0.99, prob));

    const thr = 1 / (1 + Math.max(0.5, opts.costFn));
    const p = PROMPTS[opts.language] ?? PROMPTS["en-IN"];
    const silenceHalluc = rms_db < -42 && opts.text.trim().length >= 3;
    const loopHalluc = isHallucinationLoopBrowser(opts.text);
    const vadCutoff = tail_cutoff_ratio >= 0.9 && rms_db > -38;

    let action: BrowserGuardDecision["action"] = "PROCEED";
    let bucket_hint = "PASS";
    let reply = "";
    if (silenceHalluc || loopHalluc) {
      action = "RETRY";
      bucket_hint = "ACOUSTIC_FAIL";
      reasons.unshift(
        silenceHalluc
          ? `Silence hallucination: transcript emitted on near-silent audio (${rms_db.toFixed(1)} dB).`
          : "ASR hallucination repetition loop detected."
      );
      reply = p.RETRY;
    } else if (vadCutoff) {
      action = "RETRY";
      bucket_hint = "ACOUSTIC_FAIL";
      reasons.unshift(`Mid-sentence VAD cutoff detected (tail/speech RMS ratio ${tail_cutoff_ratio.toFixed(2)}).`);
      reply = p.RETRY_CUTOFF;
    } else if (prob >= Math.max(thr + 0.25, 0.55) || snr_est_db < 6 || clipping_ratio >= 0.02) {
      action = "RETRY";
      bucket_hint = "ACOUSTIC_FAIL";
      if (!reasons.length) reasons.push(`High acoustic risk (${Math.round(prob * 100)}% >= retry cutoff).`);
      reply = p.RETRY;
    } else if (question_prob >= 0.35 && question_prob <= 0.68 && opts.text.trim()) {
      action = "CONFIRM";
      bucket_hint = "PROSODY_FLIP";
      reasons.unshift(`Ambiguous statement vs. question pitch contour (P(question)=${Math.round(question_prob * 100)}%).`);
      reply = p.CONFIRM_PROSODY;
    } else if (prob >= thr) {
      action = "CONFIRM";
      bucket_hint = "ACOUSTIC_FAIL";
      if (!reasons.length) reasons.push(`Borderline audio risk (${Math.round(prob * 100)}% >= ${Math.round(thr * 100)}% Bayes τ*).`);
      reply = p.CONFIRM;
    } else {
      reasons.unshift(
        narrowbandPstn
          ? `Clean 8 kHz PSTN line (SNR ~${snr_est_db.toFixed(1)} dB, narrowband-calibrated risk ${Math.round(prob * 100)}%).`
          : `Clean audio (SNR ~${snr_est_db.toFixed(1)} dB, >3.4 kHz ${(high_freq_ratio * 100).toFixed(1)}%, risk ${Math.round(prob * 100)}%).`
      );
    }

    const elapsed = Math.max(0.5, Number((performance.now() - t0).toFixed(2)));
    const audio_url = URL.createObjectURL(file);

    return {
      decision: {
        action,
        risk_score: Number(prob.toFixed(4)),
        risk_threshold: Number(thr.toFixed(4)),
        question_prob: Number(question_prob.toFixed(4)),
        latency_ms: elapsed,
        reasons: reasons.slice(0, 2),
        suggested_reply: reply,
        bucket_hint,
      },
      spectral: {
        duration_s: Number(duration_s.toFixed(2)),
        rms_db: Number(rms_db.toFixed(1)),
        snr_est_db: Number(snr_est_db.toFixed(1)),
        low_freq_ratio: Number(low_freq_ratio.toFixed(4)),
        phone_band_ratio: Number(phone_band_ratio.toFixed(4)),
        high_freq_ratio: Number(high_freq_ratio.toFixed(4)),
        hum_50hz_zscore: Number(hum_50hz_zscore.toFixed(2)),
        clipping_ratio: Number(clipping_ratio.toFixed(4)),
        tail_cutoff_ratio: Number(tail_cutoff_ratio.toFixed(2)),
      },
      psd_freqs_hz,
      psd_db,
      audio_url,
      engine: "browser-web-audio",
    };
  } finally {
    ctx.close().catch(() => {});
  }
}

/* ==================== CLIENT-SIDE BEYOND-WER INDIC SCORER ==================== */

const DEV_DIGIT_MAP: Record<string, string> = {
  "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
  "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
};

const WORD_DIGITS: Record<string, string> = {
  zero: "0", shunya: "0", शून्य: "0",
  ek: "1", एक: "1", one: "1",
  do: "2", दो: "2", two: "2",
  teen: "3", तीन: "3", three: "3",
  char: "4", chaar: "4", चार: "4", four: "4",
  paanch: "5", panch: "5", पांच: "5", पाँच: "5", five: "5",
  chhe: "6", छह: "6", six: "6",
  saat: "7", सात: "7", seven: "7",
  aath: "8", आठ: "8", eight: "8",
  nau: "9", नौ: "9", nine: "9",
  das: "10", दस: "10", ten: "10",
  pandrah: "15", पंद्रह: "15", पन्द्रह: "15", fifteen: "15",
  satrah: "17", सत्रह: "17", seventeen: "17",
  pachas: "50", पचास: "50", fifty: "50",
  sattar: "70", सत्तर: "70", seventy: "70",
};

const NEGATIONS = new Set([
  "not", "no", "never", "dont", "don't", "cannot", "cant", "can't", "without", "stop",
  "nahi", "nahin", "nai", "mat", "na", "bina", "nako", "naka", "naahi",
  "नहीं", "नहि", "मत", "ना", "बिना", "नाही", "नको", "नका",
  "இல்லை", "வேண்டாம்", "illai", "vendam",
  "కాదు", "వద్దు", "లేదు", "vaddu", "ledu",
  "ಇಲ್ಲ", "ಬೇಡ", "illa", "beda",
  "নয়", "নাই", "નહીં", "ના", "નથી", "nathi", "ਨਹੀਂ", "ਨਾ",
]);

function normalizeVanilla(s: string): string[] {
  return (s || "")
    .toLowerCase()
    .replace(/[^\w\s\u0900-\u0D7F]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .split(" ")
    .filter(Boolean);
}

export function normalizeIndicBrowser(text: string): string[] {
  let s = (text || "").normalize("NFC").replace(/[\u200d\u200c\u093c]/g, "");
  s = s.replace(/[०-९]/g, (d) => DEV_DIGIT_MAP[d] ?? d).toLowerCase();
  s = s.replace(/(\d),(\d)/g, "$1$2");
  s = s.replace(/(?:^|(?<=[\s,।?!.\-]))(paanch\s+sau|panch\s+sau|पाँच\s+सौ|पांच\s+सौ|five\s+hundred)(?=$|[\s,।?!.\-])/gi, " 500 ");
  s = s.replace(/(?:^|(?<=[\s,।?!.\-]))(ek\s+hazaar|ek\s+hazar|एक\s+हजार|एक\s+हज़ार|one\s+thousand)(?=$|[\s,।?!.\-])/gi, " 1000 ");
  s = s.replace(/(?:^|(?<=[\s,।?!.\-]))(dedh\s+lakh|डेढ़\s+लाख)(?=$|[\s,।?!.\-])/gi, " 150000 ");
  s = s.replace(/(?:^|(?<=[\s,।?!.\-]))(rs\.?|rupees|rupaye|रुपये|रुपए|₹|ரூபீஸ்|ரூபாய்)(?=$|[\s,।?!.\-])/gi, " inr ");
  s = s.replace(/[^\w\s\u0900-\u0D7F]/g, " ").replace(/\s+/g, " ").trim();
  if (!s) return [];
  return s.split(" ").map((tok) => WORD_DIGITS[tok] ?? tok);
}

function levenshteinWer(ref: string[], hyp: string[]): number {
  if (!ref.length) return hyp.length ? 1 : 0;
  const m = ref.length;
  const n = hyp.length;
  const dp = Array.from({ length: n + 1 }, (_, j) => j);
  for (let i = 1; i <= m; i++) {
    let prev = dp[0];
    dp[0] = i;
    for (let j = 1; j <= n; j++) {
      const cur = dp[j];
      const cost = ref[i - 1] === hyp[j - 1] ? 0 : 1;
      dp[j] = Math.min(dp[j] + 1, dp[j - 1] + 1, prev + cost);
      prev = cur;
    }
  }
  return dp[n] / m;
}

export function isHallucinationLoopBrowser(text: string): boolean {
  const toks = normalizeIndicBrowser(text);
  if (toks.length < 3) return false;
  let run = 1;
  for (let i = 1; i < toks.length; i++) {
    if (toks[i] === toks[i - 1]) {
      run++;
      if (run >= (toks[i].length >= 4 ? 3 : 4)) return true;
    } else run = 1;
  }
  if (toks.length >= 6) {
    for (let i = 0; i <= toks.length - 6; i++) {
      if (toks[i] === toks[i + 2] && toks[i + 1] === toks[i + 3] && toks[i] === toks[i + 4] && toks[i + 1] === toks[i + 5]) {
        return true;
      }
    }
  }
  return false;
}

export interface PlaygroundScore {
  vanillaWer: number;
  fairWer: number;
  bucket: "PASS" | "HARMLESS_DRIFT" | "LINGUISTIC_DOMAIN_FAIL" | "PROSODY_FLIP";
  isFailure: boolean;
  deceptivePass: boolean;
  reasons: string[];
}

export function scoreIndicPairInBrowser(refText: string, hypText: string): PlaygroundScore {
  const refV = normalizeVanilla(refText);
  const hypV = normalizeVanilla(hypText);
  const vanillaWer = levenshteinWer(refV, hypV);

  const refN = normalizeIndicBrowser(refText);
  const hypN = normalizeIndicBrowser(hypText);
  const fairWer = levenshteinWer(refN, hypN);

  const hasNeg = (s: string) =>
    s
      .normalize("NFC")
      .replace(/[\u200d\u200c\u093c]/g, "")
      .split(/[\s,।?!.\-"'()]+/)
      .some((t) => NEGATIONS.has(t.toLowerCase()));

  const negFlip = hasNeg(refText) !== hasNeg(hypText);
  const nums = (arr: string[]) => arr.filter((t) => /\d/.test(t)).sort().join(",");
  const entityFlip = nums(refN) !== "" && nums(refN) !== nums(hypN);
  const prosodyFlip = refText.includes("?") !== hypText.includes("?");
  const loopFlag = isHallucinationLoopBrowser(hypText) && !isHallucinationLoopBrowser(refText);

  const broken = negFlip || entityFlip || prosodyFlip || loopFlag || fairWer > 0.25;
  const deceptivePass = vanillaWer <= 0.18 && broken;

  const reasons: string[] = [];
  if (negFlip) reasons.push("Negation / polarity flipped across 8-language Indic guard.");
  if (entityFlip) reasons.push(`Numeric entity mismatch: ref=[${nums(refN)}] vs hyp=[${nums(hypN)}].`);
  if (prosodyFlip) reasons.push(`Prosody '?' vs '.' flipped.`);
  if (loopFlag) reasons.push("ASR repetition-loop hallucination detected.");
  if (fairWer > 0.25) reasons.push(`Fair WER ${(fairWer * 100).toFixed(0)}% exceeds 25% cutoff.`);

  let bucket: PlaygroundScore["bucket"] = "PASS";
  if (!broken) {
    if (vanillaWer >= 0.2 && fairWer <= 0.12) {
      bucket = "HARMLESS_DRIFT";
      reasons.push(`Harmless Indic script/numeral drift (Vanilla ${(vanillaWer * 100).toFixed(0)}% → Fair ${(fairWer * 100).toFixed(0)}%).`);
    } else {
      reasons.push("Meaning preserved — safe to route via default path.");
    }
  } else if (prosodyFlip && !negFlip && !entityFlip && fairWer <= 0.25) {
    bucket = "PROSODY_FLIP";
  } else {
    bucket = "LINGUISTIC_DOMAIN_FAIL";
  }

  return { vanillaWer, fairWer, bucket, isFailure: broken, deceptivePass, reasons };
}
