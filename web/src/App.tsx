import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  AudioWaveform,
  Check,
  Copy,
  ListFilter,
  Mic,
  ShieldCheck,
  Sparkles,
  Square,
  Upload,
  Wrench,
} from "lucide-react";
import { F0ContourChart, PsdMiniChart, RocChart } from "./components/Charts";
import type {
  ABCompareReport,
  CalibrationReport,
  EvalResult,
  GuardBench,
  JudgeStabilityReport,
  KeytermFix,
  ModelCard,
  RunPayload,
  TtsAuditItem,
} from "./types";

type TabKey = "overview" | "inspector" | "autofix" | "guard";

function bucketClass(bucket: string): string {
  if (bucket === "PASS" || bucket === "HARMLESS_DRIFT") return "green";
  if (bucket === "PROSODY_FLIP") return "blue";
  if (bucket === "SYSTEM_FAULT") return "red";
  return "amber";
}

function actionClass(action: string): string {
  if (action === "PROCEED") return "green";
  if (action === "CONFIRM") return "amber";
  if (action === "RETRY" || action === "ESCALATE") return "red";
  return "";
}

function cleanDisplay(text: string): string {
  return (text || "").replace(/\([A-Za-z0-9\s\-]+\)/g, "").replace(/\s{2,}/g, " ").trim();
}

const SDK_SNIPPET = `from vaanieval import VaaniGuard

guard = VaaniGuard.from_bundle("models/", cost_fn=5.0, cost_fp=1.0)
decision = guard.check("call.wav", text=transcript, prev_turn=last_agent_line)

if decision.action == "RETRY":
    speak(decision.suggested_reply)   # Regional noise-retry prompt
elif decision.action == "CONFIRM":
    speak(decision.suggested_reply)   # Confirm ambiguous '?' vs '.' turn`;

export default function App() {
  const [tab, setTab] = useState<TabKey>("overview");
  const [run, setRun] = useState<RunPayload | null>(null);
  const [cal, setCal] = useState<CalibrationReport | null>(null);
  const [card, setCard] = useState<ModelCard | null>(null);
  const [keyterms, setKeyterms] = useState<KeytermFix[]>([]);
  const [bench, setBench] = useState<GuardBench | null>(null);
  const [abCompare, setAbCompare] = useState<ABCompareReport | null>(null);
  const [judgeStab, setJudgeStab] = useState<JudgeStabilityReport | null>(null);
  const [ttsAudit, setTtsAudit] = useState<TtsAuditItem[]>([]);
  const [liveMode, setLiveMode] = useState(false);

  const [filter, setFilter] = useState("ALL");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [costFn, setCostFn] = useState(5);
  const [copied, setCopied] = useState<string | null>(null);

  // Live Guardrail playground state
  const [liveText, setLiveText] = useState("refund approved");
  const [livePrev, setLivePrev] = useState("Your Rs 500 refund was processed yesterday.");
  const [liveLang, setLiveLang] = useState("hi-IN");
  const [liveResult, setLiveResult] = useState<any>(null);
  const [liveBusy, setLiveBusy] = useState(false);
  const [liveErr, setLiveErr] = useState("");
  const [recording, setRecording] = useState(false);
  const [demoSampleId, setDemoSampleId] = useState<string>("");
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    Promise.all([
      fetch("/demo/run.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/calibration.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/model_card.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/keyterms.json").then((r) => (r.ok ? r.json() : [])),
      fetch("/demo/guard_bench.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/ab_compare.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/judge_stability.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/tts_audit.json").then((r) => (r.ok ? r.json() : [])),
      fetch("/api/health").then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]).then(([rData, cData, mData, kData, bData, abData, jsData, ttsData, health]) => {
      setRun(rData);
      setCal(cData);
      setCard(mData);
      setKeyterms(Array.isArray(kData) ? kData : []);
      setBench(bData);
      setAbCompare(abData);
      setJudgeStab(jsData);
      setTtsAudit(Array.isArray(ttsData) ? ttsData : []);
      setLiveMode(Boolean(health && health.mode === "live"));
      const firstPlayable = (rData?.results ?? []).find((x: EvalResult) => x.audio_public_url);
      if (firstPlayable) setDemoSampleId(firstPlayable.clip.id);
      if (rData?.top_triage_ids?.[0]) {
        setSelectedId(rData.top_triage_ids[0]);
      } else if (rData?.results?.[0]) {
        setSelectedId(rData.results[0].clip.id);
      }
    });
  }, []);

  const results = run?.results ?? [];

  const heroClip: EvalResult | null = useMemo(() => {
    const qWithAudio = results.find((r) => r.clip.is_question && r.audio_public_url && r.prosody && r.prosody.f0_contour_st.length > 3);
    return qWithAudio ?? results[0] ?? null;
  }, [results]);

  const filtered = useMemo(() => {
    const topSet = new Set(run?.top_triage_ids ?? []);
    return results
      .filter((r) => {
        if (filter === "ALL") return true;
        if (filter === "LISTEN") return topSet.has(r.clip.id);
        if (filter === "Q") return r.clip.is_question === true;
        if (filter === "S") return r.clip.is_question === false;
        if (filter === "HI") return r.clip.language === "hi-IN";
        if (filter === "MR") return r.clip.language === "mr-IN";
        if (filter === "MUCS") return r.clip.source_dataset.includes("MUCS");
        if (filter === "DIAR") return r.clip.source_dataset.includes("indic-diarbench");
        if (filter === "ACOUSTIC") return r.failure_bucket === "ACOUSTIC_FAIL";
        return true;
      })
      .sort((a, b) => b.triage_score - a.triage_score);
  }, [results, filter, run]);

  const selected: EvalResult | null = useMemo(() => {
    return results.find((r) => r.clip.id === selectedId) ?? filtered[0] ?? null;
  }, [results, selectedId, filtered]);

  const tau = 1 / (1 + costFn);

  const routingStats = useMemo(() => {
    if (!results.length) return { fastPct: 0, escalatePct: 0, estSavingsPct: 0 };
    const escalated = results.filter((r) => Math.min(0.99, Math.max(0.02, r.triage_score * 0.7)) >= tau).length;
    const fastPct = ((results.length - escalated) / results.length) * 100;
    const estCost = (fastPct / 100) * 1.0 + (escalated / results.length) * 1.45;
    const estSavingsPct = ((1.45 - estCost) / 1.45) * 100;
    return { fastPct, escalatePct: 100 - fastPct, estSavingsPct };
  }, [results, tau]);

  const copyText = (key: string, value: string) => {
    navigator.clipboard.writeText(value);
    setCopied(key);
    setTimeout(() => setCopied(null), 1500);
  };

  async function handleFilePredict(file: File) {
    setLiveErr("");
    if (!liveMode) {
      setLiveErr("Static Explorer mode active — run `vaanieval serve` locally to analyze uploaded WAV/MP3 files live.");
      return;
    }
    setLiveBusy(true);
    try {
      const fd = new FormData();
      fd.append("file", file);
      fd.append("text", liveText);
      fd.append("prev_turn", livePrev);
      fd.append("language", liveLang);
      fd.append("cost_fn", String(costFn));
      fd.append("cost_fp", "1");
      const resp = await fetch("/api/predict", { method: "POST", body: fd });
      if (!resp.ok) throw new Error(await resp.text());
      setLiveResult(await resp.json());
    } catch (e: any) {
      setLiveErr(String(e?.message ?? e));
    } finally {
      setLiveBusy(false);
    }
  }

  async function toggleMicRecording() {
    setLiveErr("");
    if (recording && mediaRecRef.current) {
      mediaRecRef.current.stop();
      setRecording(false);
      return;
    }
    if (!liveMode) {
      setLiveErr("Mic live scoring needs local FastAPI — run `vaanieval serve` locally, or pick a real bundled clip below.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunksRef.current = [];
      const mr = new MediaRecorder(stream);
      mediaRecRef.current = mr;
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const blob = new Blob(chunksRef.current, { type: "audio/webm" });
        const file = new File([blob], "mic_capture.webm", { type: "audio/webm" });
        await handleFilePredict(file);
      };
      mr.start();
      setRecording(true);
    } catch (e: any) {
      setLiveErr(`Mic error: ${e?.message ?? e}`);
    }
  }

  function simulateBundledGuard(clipId: string) {
    const r = results.find((x) => x.clip.id === clipId);
    if (!r || !r.spectral) return;
    const prob = Math.min(0.99, Math.max(0.02, r.triage_score * 0.72));
    const qProb = r.question_prob ?? 0.25;
    let action: "PROCEED" | "CONFIRM" | "RETRY" = "PROCEED";
    let reply = "";
    if (prob >= Math.max(tau + 0.25, 0.55) || r.spectral.snr_est_db < 10) {
      action = "RETRY";
      reply = ttsAudit.find((t) => t.language === r.clip.language && t.action === "RETRY")?.text ?? "Thoda shor aa raha hai, kya aap ek baar phir se bol sakte hain?";
    } else if ((qProb >= 0.35 && qProb <= 0.68) || prob >= tau) {
      action = "CONFIRM";
      reply = ttsAudit.find((t) => t.action === "CONFIRM")?.text ?? "Just confirm kar raha hoon — kya aap ye pooch rahe hain ya confirm kar rahe hain?";
    }
    setLiveResult({
      decision: {
        action,
        risk_score: prob,
        risk_threshold: tau,
        latency_ms: bench?.p50_ms ?? 26.0,
        reasons: r.reasons,
        suggested_reply: reply,
      },
      audio_url: r.audio_public_url,
      clip_ref: r.clip.reference_text,
    });
  }

  const pa = card?.prosody_ablation;
  const paModels = pa?.models;

  return (
    <div className="shell">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark">
              <AudioWaveform size={15} />
            </div>
            <span>VaaniEval</span>
            <span className="brand-sub">Voice QA &amp; Auto-Fix Copilot for Indian Voice AI</span>
          </div>
          <div className="topbar-right">
            <span className="pill green">
              <ShieldCheck size={12} /> Zero Synthetic Noise
            </span>
            <span className={`pill ${liveMode ? "blue" : ""}`}>
              {liveMode ? "Live Local Mode" : "Static Explorer (Zero API Keys)"}
            </span>
          </div>
        </div>
      </header>

      <main className="container">
        {/* Top Telemetry Strip */}
        <section className="kpi-strip">
          <div className="kpi">
            <div className="kpi-label">Real Clips Analyzed</div>
            <div className="kpi-val">{run?.summary.n ?? "—"}</div>
            <div className="kpi-sub">
              n_eff = {run?.summary.n_eff ?? "—"} across {run?.summary.n_groups ?? "—"} speaker groups
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Scorer Calibration AUC</div>
            <div className="kpi-val" style={{ color: "#60a5fa" }}>
              {cal ? cal.auc_vaanieval.toFixed(3) : "—"}
            </div>
            <div className="kpi-sub">
              vs Vanilla WER {cal ? cal.auc_vanilla_wer.toFixed(3) : "—"} (
              {cal ? `+${cal.delta_auc.delta.toFixed(3)}` : "—"})
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">F0 + Context &lsquo;?&rsquo; AUC</div>
            <div className="kpi-val" style={{ color: "#6ee7b7" }}>
              {paModels?.fusion ? paModels.fusion.auc.toFixed(3) : "—"}
            </div>
            <div className="kpi-sub">
              Text {paModels?.text_only.auc.toFixed(3) ?? "—"} · F0 {paModels?.fourier_f0_only.auc.toFixed(3) ?? "—"}
            </div>
          </div>
          <div className="kpi">
            <div className="kpi-label">Listen First Queue</div>
            <div className="kpi-val" style={{ color: "#fcd34d" }}>
              {run?.top_triage_ids.length ?? "—"}
            </div>
            <div className="kpi-sub">highest-risk turns ranked first</div>
          </div>
          <div className="kpi">
            <div className="kpi-label">VaaniGuard CPU Latency</div>
            <div className="kpi-val">{bench ? `${bench.p50_ms.toFixed(1)} ms` : "—"}</div>
            <div className="kpi-sub">
              p95 {bench ? `${bench.p95_ms.toFixed(1)} ms` : "—"} · ~0 ms parallel w/ STT
            </div>
          </div>
        </section>

        {/* Honest disclosure banner */}
        {card && card.label_source === "real_asr_failure" ? (
          <div
            className="notice"
            style={{
              background: "rgba(16, 185, 129, 0.08)",
              borderColor: "rgba(16, 185, 129, 0.28)",
              color: "#a7f3d0",
            }}
          >
            <strong>Live Sarvam Verified:</strong> All <span className="mono">{run?.summary.n}</span> transcripts, WERs,
            Auto-Fix A/B lift, and <span className="mono">failure_predictor.joblib</span> were measured live on{" "}
            <span className="mono">saaras:v4</span> &amp; <span className="mono">sarvam-105b</span> (p50 STT{" "}
            <span className="mono">{run?.summary.latency_ms?.p50?.toFixed(0) ?? "—"} ms</span> · p95{" "}
            <span className="mono">{run?.summary.latency_ms?.p95?.toFixed(0) ?? "—"} ms</span>
            {judgeStab ? ` · 105B judge flip rate ${(judgeStab.flip_rate * 100).toFixed(0)}%` : ""}) using real{" "}
            <span className="mono">CC-BY-4.0</span> audio.
          </div>
        ) : (
          card &&
          card.label_source.includes("pending_sarvam_key") && (
            <div className="notice">
              <strong>Transparent Status:</strong> All audio, STFT spectrograms, Welch PSDs, speaker-normalized{" "}
              <span className="mono">F0</span> prosody labels, calibration traps, and latency benchmarks are{" "}
              <strong>100% real measured data</strong>. Add <span className="mono">SARVAM_API_KEY</span> to{" "}
              <span className="mono">.env</span> and run <span className="mono">vaanieval run --target sarvam</span> for
              live <span className="mono">saaras:v4</span> transcripts.
            </div>
          )
        )}

        {/* Navigation Tabs */}
        <nav className="tabs">
          <button className={`tab-btn ${tab === "overview" ? "active" : ""}`} onClick={() => setTab("overview")}>
            <Activity size={14} /> 1. Triage &amp; Overview
          </button>
          <button className={`tab-btn ${tab === "inspector" ? "active" : ""}`} onClick={() => setTab("inspector")}>
            <ListFilter size={14} /> 2. Call Inspector ({results.length})
          </button>
          <button className={`tab-btn ${tab === "autofix" ? "active" : ""}`} onClick={() => setTab("autofix")}>
            <Wrench size={14} /> 3. Auto-Fix &amp; Stats
          </button>
          <button className={`tab-btn ${tab === "guard" ? "active" : ""}`} onClick={() => setTab("guard")}>
            <Sparkles size={14} /> 4. Live Guardrail SDK
          </button>
        </nav>

        {/* TAB 1: OVERVIEW */}
        {tab === "overview" && (
          <>
            {heroClip && (
              <section className="hero">
                <div>
                  <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
                    <span className="pill blue">Real Indic-DiarBench Turn (CC-BY-4.0)</span>
                    <span className={`pill ${bucketClass(heroClip.failure_bucket)}`}>{heroClip.failure_bucket}</span>
                  </div>
                  <h1>Stop listening to 200 calls to find the 10 that broke.</h1>
                  <p>
                    VaaniEval uses analysis-only Fourier diagnostics, speaker-normalized <strong>F0 pitch + previous-turn context</strong>,
                    and calibrated statistics to catch harmless Hinglish drift, noisy acoustics, missing code-switch vocabulary, and{" "}
                    <strong>statement (.) vs question (?)</strong> flips that plain WER misses.
                  </p>
                  <div className="transcript-box">
                    {heroClip.clip.prev_turn_text && (
                      <div className="prev">Prev turn: &ldquo;{cleanDisplay(heroClip.clip.prev_turn_text)}&rdquo;</div>
                    )}
                    <div className="cur">&ldquo;{cleanDisplay(heroClip.clip.reference_text)}&rdquo;</div>
                    {heroClip.transcription && heroClip.transcription.text && (
                      <div className="prev" style={{ marginTop: 6, color: "#93c5fd" }}>
                        saaras:v4: &ldquo;{heroClip.transcription.text}&rdquo;
                        {heroClip.vanilla_wer !== null && heroClip.vanilla_wer !== undefined && (
                          <span className="mono" style={{ marginLeft: 8, color: "#cbd5e1" }}>
                            (Vanilla {(heroClip.vanilla_wer * 100).toFixed(0)}% · Fair{" "}
                            {((heroClip.fair_wer ?? 0) * 100).toFixed(0)}%)
                          </span>
                        )}
                      </div>
                    )}
                    {heroClip.audio_public_url && <audio controls src={heroClip.audio_public_url} preload="metadata" />}
                  </div>
                  <div style={{ display: "flex", gap: 10, marginTop: 14, flexWrap: "wrap" }}>
                    <button
                      className="btn primary"
                      onClick={() => {
                        setSelectedId(heroClip.clip.id);
                        setTab("inspector");
                      }}
                    >
                      Inspect Full Spectrogram
                    </button>
                    <button className="btn" onClick={() => setTab("autofix")}>
                      View Auto-Fix Keyterms ({keyterms.length})
                    </button>
                  </div>
                </div>
                <div className="hero-visual">
                  {heroClip.spectrogram_file && (
                    <img src={`/demo/spectrograms/${heroClip.spectrogram_file}`} alt="STFT Spectrogram & Welch PSD" />
                  )}
                  <div style={{ marginTop: 10 }}>
                    <F0ContourChart
                      times={heroClip.prosody?.f0_times_s ?? []}
                      contourSt={heroClip.prosody?.f0_contour_st ?? []}
                      isQuestion={heroClip.clip.is_question}
                    />
                  </div>
                </div>
              </section>
            )}

            <div className="grid-2" style={{ marginBottom: 16 }}>
              <div className="card">
                <h3 className="card-title">Meta-Calibration: VaaniEval vs Vanilla WER</h3>
                <p className="card-desc">
                  Evaluated on {cal?.n_controls ?? 0} labeled controls (valid Indic variants, slop, negation/unit/prosody traps).
                  Cohen&rsquo;s &kappa; = <span className="mono">{cal?.kappa_vaanieval.toFixed(3)}</span> vs Vanilla{" "}
                  <span className="mono">{cal?.kappa_vanilla_wer.toFixed(3)}</span>.
                </p>
                {cal && (
                  <RocChart
                    vanilla={cal.roc_vanilla}
                    vaanieval={cal.roc_vaanieval}
                    aucVanilla={cal.auc_vanilla_wer}
                    aucVaani={cal.auc_vaanieval}
                  />
                )}
              </div>

              <div className="card">
                <h3 className="card-title">Real &lsquo;?&rsquo; vs &lsquo;.&rsquo; Prosody Ablation (StratifiedGroupKFold)</h3>
                <p className="card-desc">
                  Trained strictly on real punctuated turns from <span className="mono">sarvamai/indic-diarbench</span>{" "}
                  (n={pa?.n ?? 0}, n_eff={pa?.n_eff ?? 0}, {pa?.n_groups ?? 0} speaker groups).
                </p>
                {paModels && (
                  <div>
                    {[paModels.fusion, paModels.text_only, paModels.fourier_f0_only, paModels.language_shortcut_audit].map(
                      (m, idx) => (
                        <div className="bar-row" key={m.name}>
                          <div className="bar-head">
                            <span>{m.name}</span>
                            <span className="mono">
                              AUC {m.auc.toFixed(3)}{" "}
                              <span style={{ color: "#64748b" }}>
                                [{m.ci_low.toFixed(2)}–{m.ci_high.toFixed(2)}]
                              </span>
                            </span>
                          </div>
                          <div className="bar-track">
                            <div
                              className={`bar-fill ${idx === 0 ? "green" : idx === 3 ? "amber" : ""}`}
                              style={{ width: `${Math.max(4, m.auc * 100)}%` }}
                            />
                          </div>
                        </div>
                      )
                    )}
                    <div style={{ fontSize: 11.5, color: "#8b94a7", marginTop: 12 }}>
                      Language-ID cheat check guards against shortcut learning. Fusion &Delta;AUC vs Text ={" "}
                      <span className="mono">
                        {pa?.delta_fusion_vs_text
                          ? `${pa.delta_fusion_vs_text.delta >= 0 ? "+" : ""}${pa.delta_fusion_vs_text.delta.toFixed(3)}`
                          : "—"}
                      </span>
                    </div>
                  </div>
                )}
              </div>
            </div>

            <div className="grid-2">
              <div className="card">
                <h3 className="card-title">Priority Triage Queue (Top 8 Calls to Listen First)</h3>
                <p className="card-desc">Zero-label ranking from Fourier noise/hum/HF loss + F0 question uncertainty.</p>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>Clip</th>
                        <th>Bucket</th>
                        <th>SNR</th>
                        <th>Risk</th>
                      </tr>
                    </thead>
                    <tbody>
                      {results
                        .slice()
                        .sort((a, b) => b.triage_score - a.triage_score)
                        .slice(0, 8)
                        .map((r) => (
                          <tr
                            key={r.clip.id}
                            className="clickable"
                            onClick={() => {
                              setSelectedId(r.clip.id);
                              setTab("inspector");
                            }}
                          >
                            <td className="mono">{r.clip.id}</td>
                            <td>
                              <span className={`pill ${bucketClass(r.failure_bucket)}`}>{r.failure_bucket}</span>
                            </td>
                            <td className="mono">{r.spectral?.snr_est_db.toFixed(1)} dB</td>
                            <td className="mono">{r.triage_score.toFixed(2)}</td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>

              <div className="card">
                <h3 className="card-title">Top Acoustic Drivers (Fourier Feature Weights)</h3>
                <p className="card-desc">
                  Standardized linear coefficients from <span className="mono">model_card.json</span> (real SNR-only AUC{" "}
                  <span className="mono">{card?.metrics.snr_only_baseline.auc.toFixed(3) ?? "—"}</span> · Dataset-ID cheat{" "}
                  <span className="mono">{card?.metrics.dataset_id_cheat_audit.auc.toFixed(3) ?? "—"}</span>).
                </p>
                {(card?.feature_weights ?? []).slice(0, 7).map((fw) => (
                  <div className="bar-row" key={fw.feature}>
                    <div className="bar-head">
                      <span className="mono" style={{ fontSize: 11.5 }}>
                        {fw.feature}
                      </span>
                      <span className="mono" style={{ color: fw.coef >= 0 ? "#fca5a5" : "#6ee7b7" }}>
                        {fw.coef >= 0 ? "+" : ""}
                        {fw.coef.toFixed(2)}
                      </span>
                    </div>
                    <div className="bar-track">
                      <div
                        className={`bar-fill ${fw.coef >= 0 ? "red" : "green"}`}
                        style={{ width: `${Math.min(100, fw.abs_coef * 42)}%` }}
                      />
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </>
        )}

        {/* TAB 2: CALL INSPECTOR */}
        {tab === "inspector" && (
          <>
            <div className="chips">
              {[
                ["ALL", `All (${results.length})`],
                ["LISTEN", "Listen First"],
                ["ACOUSTIC", "Acoustic Fail"],
                ["Q", "Questions '?'"],
                ["S", "Statements '.'"],
                ["HI", "Hindi / Hinglish"],
                ["MR", "Marathi"],
                ["DIAR", "Indic-DiarBench"],
                ["MUCS", "MUCS-Hinglish"],
              ].map(([key, label]) => (
                <button key={key} className={`chip ${filter === key ? "active" : ""}`} onClick={() => setFilter(key)}>
                  {label}
                </button>
              ))}
            </div>

            <div className="inspector-split">
              <div className="table-wrap">
                <table>
                  <thead>
                    <tr>
                      <th>Clip ID</th>
                      <th>Type</th>
                      <th>SNR</th>
                      <th>&gt;3.4kHz</th>
                      <th>F0 Slope</th>
                      <th>Triage</th>
                    </tr>
                  </thead>
                  <tbody>
                    {filtered.map((r) => (
                      <tr
                        key={r.clip.id}
                        className={`clickable ${selected?.clip.id === r.clip.id ? "selected" : ""}`}
                        onClick={() => setSelectedId(r.clip.id)}
                      >
                        <td className="mono">
                          {r.clip.id}
                          <div style={{ fontSize: 10.5, color: "#64748b", fontFamily: "var(--sans)" }}>
                            {r.clip.reference_text.slice(0, 52)}
                          </div>
                        </td>
                        <td>
                          <span className={`pill ${bucketClass(r.failure_bucket)}`}>
                            {r.clip.is_question === true ? "? Q" : r.clip.is_question === false ? ". S" : "CM"}
                          </span>
                        </td>
                        <td className="mono">{r.spectral?.snr_est_db.toFixed(1)}</td>
                        <td className="mono">{((r.spectral?.high_freq_ratio ?? 0) * 100).toFixed(1)}%</td>
                        <td className="mono">{r.prosody?.f0_terminal_slope_st_s.toFixed(1)}</td>
                        <td className="mono">{r.triage_score.toFixed(2)}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>

              {selected && (
                <aside className="drawer">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                    <span className="mono" style={{ fontSize: 12, color: "#93c5fd" }}>
                      {selected.clip.id}
                    </span>
                    <span className={`pill ${bucketClass(selected.failure_bucket)}`}>{selected.failure_bucket}</span>
                  </div>
                  <div className="transcript-box" style={{ marginTop: 10 }}>
                    {selected.clip.prev_turn_text && (
                      <div className="prev">Prev turn: &ldquo;{selected.clip.prev_turn_text}&rdquo;</div>
                    )}
                    <div className="cur">&ldquo;{selected.clip.reference_text}&rdquo;</div>
                    {selected.transcription && !selected.transcription.error_type && (
                      <div className="prev" style={{ marginTop: 8, color: "#93c5fd" }}>
                        <strong>saaras:v4 ({selected.transcription.latency_ms.toFixed(0)} ms):</strong>{" "}
                        &ldquo;{selected.transcription.text}&rdquo;
                        <div className="mono" style={{ marginTop: 4, fontSize: 10.5, color: "#cbd5e1" }}>
                          Vanilla WER: {((selected.vanilla_wer ?? 0) * 100).toFixed(1)}% · Fair WER:{" "}
                          {((selected.fair_wer ?? 0) * 100).toFixed(1)}%
                        </div>
                      </div>
                    )}
                  </div>

                  {selected.audio_public_url && (
                    <audio controls key={selected.clip.id} src={selected.audio_public_url} preload="metadata" />
                  )}

                  {selected.spectrogram_file && (
                    <img src={`/demo/spectrograms/${selected.spectrogram_file}`} alt="STFT Spectrogram" />
                  )}

                  <F0ContourChart
                    times={selected.prosody?.f0_times_s ?? []}
                    contourSt={selected.prosody?.f0_contour_st ?? []}
                    isQuestion={selected.clip.is_question}
                  />
                  <div style={{ marginTop: 8 }}>
                    <PsdMiniChart freqs={selected.psd_freqs_hz} db={selected.psd_db} />
                  </div>

                  {selected.spectral && (
                    <div className="stat-grid">
                      <div className="stat-box">
                        <div className="k">Blind SNR</div>
                        <div className="v">{selected.spectral.snr_est_db.toFixed(1)} dB</div>
                      </div>
                      <div className="stat-box">
                        <div className="k">&gt;3.4 kHz Energy</div>
                        <div className="v">{(selected.spectral.high_freq_ratio * 100).toFixed(1)}%</div>
                      </div>
                      <div className="stat-box">
                        <div className="k">50 Hz Hum z-score</div>
                        <div className="v">{selected.spectral.hum_50hz_zscore.toFixed(1)}</div>
                      </div>
                      <div className="stat-box">
                        <div className="k">Voicing Conf.</div>
                        <div className="v">{selected.prosody?.voicing_confidence.toFixed(2) ?? "—"}</div>
                      </div>
                    </div>
                  )}

                  <div style={{ fontSize: 12, color: "#cbd5e1", lineHeight: 1.55 }}>
                    <strong>Diagnosis:</strong> {selected.reasons.join(" ")}
                    <div style={{ marginTop: 6, color: "#6ee7b7" }}>
                      <strong>Fix:</strong> {selected.recommended_fix}
                    </div>
                  </div>
                </aside>
              )}
            </div>
          </>
        )}

        {/* TAB 3: AUTO-FIX & STATS */}
        {tab === "autofix" && (
          <div style={{ display: "grid", gap: 16 }}>
            {abCompare && (
              <div className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
                  <div>
                    <h3 className="card-title" style={{ margin: 0 }}>
                      Live A/B Gate: {abCompare.cohort ?? "Baseline vs Auto-Fix"}
                    </h3>
                    <p className="card-desc" style={{ marginBottom: 0, marginTop: 4 }}>
                      {abCompare.reason}
                    </p>
                  </div>
                  <span className={`pill ${abCompare.exit_code === 1 ? "red" : abCompare.status === "PASS" ? "green" : "amber"}`}>
                    {abCompare.status} · EXIT {abCompare.exit_code}
                  </span>
                </div>
                <div className="stat-grid" style={{ gridTemplateColumns: "repeat(4, minmax(0, 1fr))", marginTop: 14 }}>
                  <div className="stat-box">
                    <div className="k">Pass Rate (Base &rarr; Fix)</div>
                    <div className="v">
                      {(abCompare.base_pass_rate * 100).toFixed(1)}% &rarr; {(abCompare.cand_pass_rate * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="k">Vanilla WER (Base &rarr; Fix)</div>
                    <div className="v">
                      {((abCompare.base_vanilla_wer ?? 0) * 100).toFixed(1)}% &rarr;{" "}
                      {((abCompare.cand_vanilla_wer ?? 0) * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="k">Fair WER (Base &rarr; Fix)</div>
                    <div className="v">
                      {((abCompare.base_fair_wer ?? 0) * 100).toFixed(1)}% &rarr;{" "}
                      {((abCompare.cand_fair_wer ?? 0) * 100).toFixed(1)}%
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="k">Fixed / Regressed (McNemar)</div>
                    <div className="v">
                      +{abCompare.fixed.length} / -{abCompare.regressed.length} (p={abCompare.mcnemar?.p_value.toFixed(3) ?? "—"})
                    </div>
                  </div>
                </div>
              </div>
            )}
            <div className="grid-2">
              <div className="card">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                  <h3 className="card-title" style={{ margin: 0 }}>
                    Auto-Extracted saaras:v4 Keyterms (&le;50)
                  </h3>
                  <button
                    className="btn"
                    onClick={() => copyText("kt", JSON.stringify(keyterms.map((k) => k.term), null, 2))}
                  >
                    {copied === "kt" ? <Check size={13} /> : <Copy size={13} />}
                    {copied === "kt" ? "Copied" : "Copy JSON"}
                  </button>
                </div>
                <p className="card-desc">
                  Extracted directly from <span className="mono">MUCS-Hinglish</span> code-switch English terms &amp;{" "}
                  <span className="mono">Indic-DiarBench</span> inline loanwords. Ready to pass to{" "}
                  <span className="mono">saaras:v4</span>.
                </p>
                <div className="keyterm-grid">
                  {keyterms.slice(0, 32).map((k) => (
                    <span className="kt-pill" key={k.term}>
                      <span>{k.term}</span>
                      <span className="sc">{k.score.toFixed(1)}</span>
                    </span>
                  ))}
                </div>
              </div>

              <div className="card">
                <h3 className="card-title">Smart Routing &amp; Bayes Cost Threshold (&tau;*)</h3>
                <p className="card-desc">
                  Set how costly a missed failure (<span className="mono">C_FN</span>) is relative to a polite repeat (
                  <span className="mono">C_FP = 1</span>). Computes exact Bayes cutoff{" "}
                  <span className="mono">&tau;* = C_FP / (C_FP + C_FN)</span>.
                </p>
                <div style={{ margin: "12px 0 18px" }}>
                  <div style={{ display: "flex", justifyContent: "space-between", fontSize: 12.5, marginBottom: 6 }}>
                    <span>
                      Cost Ratio <strong>{costFn}:1</strong>
                    </span>
                    <span className="mono" style={{ color: "#93c5fd" }}>
                      &tau;* = {tau.toFixed(3)}
                    </span>
                  </div>
                  <input
                    className="slider"
                    type="range"
                    min={1}
                    max={8}
                    step={1}
                    value={costFn}
                    onChange={(e) => setCostFn(Number(e.target.value))}
                  />
                </div>
                <div className="stat-grid" style={{ gridTemplateColumns: "repeat(3, minmax(0, 1fr))" }}>
                  <div className="stat-box">
                    <div className="k">Fast Default Path</div>
                    <div className="v" style={{ color: "#6ee7b7" }}>
                      {routingStats.fastPct.toFixed(0)}%
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="k">Escalated / Guarded</div>
                    <div className="v" style={{ color: "#fcd34d" }}>
                      {routingStats.escalatePct.toFixed(0)}%
                    </div>
                  </div>
                  <div className="stat-box">
                    <div className="k">Est. Cost Saved</div>
                    <div className="v" style={{ color: "#93c5fd" }}>
                      {routingStats.estSavingsPct.toFixed(1)}%
                    </div>
                  </div>
                </div>
              </div>
            </div>

            {cal && (
              <div className="card">
                <h3 className="card-title">Meta-Calibration Traps — Where Vanilla WER Lied</h3>
                <p className="card-desc">
                  Paired-bootstrap &Delta;AUC ={" "}
                  <span className="mono">
                    +{cal.delta_auc.delta.toFixed(3)} [95% CI: {cal.delta_auc.ci_low.toFixed(3)}–
                    {cal.delta_auc.ci_high.toFixed(3)}]
                  </span>{" "}
                  · VaaniEval FNR on traps ={" "}
                  <span className="mono">{(cal.false_negative_rate_on_traps.vaanieval.rate * 100).toFixed(1)}%</span> vs Vanilla
                  WER <span className="mono">{(cal.false_negative_rate_on_traps.vanilla_wer.rate * 100).toFixed(1)}%</span>.
                </p>
                <div className="table-wrap">
                  <table>
                    <thead>
                      <tr>
                        <th>ID</th>
                        <th>Category</th>
                        <th>Reference &rarr; Candidate</th>
                        <th>Vanilla WER</th>
                        <th>Fair WER</th>
                        <th>Verdict</th>
                      </tr>
                    </thead>
                    <tbody>
                      {cal.cases
                        .filter((c) => c.deceptive_pass || c.vaani_pred_bad !== c.vanilla_pred_bad)
                        .slice(0, 14)
                        .map((c) => (
                          <tr key={c.id}>
                            <td className="mono">{c.id}</td>
                            <td className="mono">{c.category}</td>
                            <td>
                              <div>{c.reference_text}</div>
                              <div style={{ fontSize: 11.5, color: "#94a3b8" }}>&rarr; {c.candidate_text || "(empty drop)"}</div>
                            </td>
                            <td className="mono">{(c.vanilla_wer * 100).toFixed(0)}%</td>
                            <td className="mono">{(c.fair_wer * 100).toFixed(0)}%</td>
                            <td>
                              <span className={`pill ${c.vaani_pred_bad ? "red" : "green"}`}>{c.bucket}</span>
                            </td>
                          </tr>
                        ))}
                    </tbody>
                  </table>
                </div>
              </div>
            )}
          </div>
        )}

        {/* TAB 4: LIVE GUARDRAIL */}
        {tab === "guard" && (
          <div className="grid-2">
            <div className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <h3 className="card-title" style={{ margin: 0 }}>
                  Drop-In 5-Line VaaniGuard SDK
                </h3>
                <button className="btn" onClick={() => copyText("sdk", SDK_SNIPPET)}>
                  {copied === "sdk" ? <Check size={13} /> : <Copy size={13} />}
                  {copied === "sdk" ? "Copied" : "Copy"}
                </button>
              </div>
              <p className="card-desc">
                Runs pure CPU (<span className="mono">p50 {bench?.p50_ms.toFixed(1) ?? "—"} ms / p95 {bench?.p95_ms.toFixed(1) ?? "—"} ms</span>)
                in parallel with <span className="mono">saaras:v4</span> STT &mdash; zero LLM call, zero net latency added.
                Includes <span className="mono">LedoitWolf</span> Mahalanobis OOD abstention.
              </p>
              <pre className="code">{SDK_SNIPPET}</pre>

              <div style={{ marginTop: 16 }}>
                <h4 className="card-title" style={{ fontSize: 13 }}>
                  CLI Commands
                </h4>
                <pre className="code">{`vaanieval fetch --recordings 2 --mucs 16
vaanieval run --target sarvam --dry-run
vaanieval run --target sarvam --out runs/baseline.json
vaanieval autofix --run runs/baseline.json --out runs/keyterms.json
vaanieval compare runs/baseline.json runs/keyterms_run.json
vaanieval train-predictor --run runs/baseline.json --out models/`}</pre>
              </div>
            </div>

            <div className="card">
              <h3 className="card-title">Live Audio Pre-Check (&lt;50 ms Local)</h3>
              <p className="card-desc">
                Upload any <span className="mono">.wav / .mp3 / .m4a / .webm</span> file (&le;5 MB, &le;30s) when running{" "}
                <span className="mono">vaanieval serve</span> locally.
              </p>
              <div style={{ display: "grid", gap: 10, marginBottom: 12 }}>
                <input
                  className="field"
                  value={liveText}
                  onChange={(e) => setLiveText(e.target.value)}
                  placeholder="Optional transcript text"
                />
                <input
                  className="field"
                  value={livePrev}
                  onChange={(e) => setLivePrev(e.target.value)}
                  placeholder="Optional previous turn context"
                />
                <select className="field" value={liveLang} onChange={(e) => setLiveLang(e.target.value)}>
                  <option value="hi-IN">Hindi / Hinglish (hi-IN)</option>
                  <option value="mr-IN">Marathi (mr-IN)</option>
                  <option value="en-IN">Indian English (en-IN)</option>
                </select>
              </div>

              <label className="dropzone" style={{ display: "block" }}>
                <Upload size={18} style={{ color: "#60a5fa", marginBottom: 6 }} />
                <div style={{ fontSize: 13, fontWeight: 500 }}>
                  {liveBusy ? "Analyzing audio..." : "Click to upload an audio clip"}
                </div>
                <div style={{ fontSize: 11.5, color: "#64748b", marginTop: 4 }}>
                  {liveMode ? "Hits local FastAPI /api/predict" : "Start locally with: vaanieval serve"}
                </div>
                <input
                  type="file"
                  accept=".wav,.mp3,.m4a,.webm,.ogg,.flac"
                  style={{ display: "none" }}
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleFilePredict(f);
                  }}
                />
              </label>

              <div style={{ display: "flex", gap: 8, marginTop: 10, flexWrap: "wrap", alignItems: "center" }}>
                <button className={`btn ${recording ? "primary" : ""}`} onClick={toggleMicRecording}>
                  {recording ? <Square size={13} /> : <Mic size={13} />}
                  {recording ? "Stop & Score Mic" : "Record Mic Live"}
                </button>
                <select
                  className="field"
                  style={{ flex: 1, minWidth: 180 }}
                  value={demoSampleId}
                  onChange={(e) => setDemoSampleId(e.target.value)}
                >
                  {results
                    .filter((x) => x.audio_public_url)
                    .map((x) => (
                      <option key={x.clip.id} value={x.clip.id}>
                        {x.clip.id} ({x.failure_bucket})
                      </option>
                    ))}
                </select>
                <button className="btn" onClick={() => simulateBundledGuard(demoSampleId)}>
                  Test Clip (τ*={tau.toFixed(2)})
                </button>
              </div>

              {liveErr && (
                <div className="notice" style={{ marginTop: 12, marginBottom: 0 }}>
                  {liveErr}
                </div>
              )}

              {liveResult && (
                <div style={{ marginTop: 14 }} className="transcript-box">
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                    <span className={`pill ${actionClass(liveResult.decision.action)}`}>
                      {liveResult.decision.action}
                    </span>
                    <span className="mono" style={{ fontSize: 11.5, color: "#94a3b8" }}>
                      {liveResult.decision.latency_ms} ms · risk {(liveResult.decision.risk_score * 100).toFixed(0)}%
                    </span>
                  </div>
                  {liveResult.clip_ref && (
                    <div className="prev" style={{ marginBottom: 4 }}>
                      &ldquo;{liveResult.clip_ref}&rdquo;
                    </div>
                  )}
                  <div style={{ fontSize: 12.5, color: "#cbd5e1" }}>{liveResult.decision.reasons.join(" ")}</div>
                  {liveResult.decision.suggested_reply && (
                    <div style={{ fontSize: 12.5, color: "#fde68a", marginTop: 6 }}>
                      Reply: &ldquo;{liveResult.decision.suggested_reply}&rdquo;
                    </div>
                  )}
                  {liveResult.audio_url && <audio controls src={liveResult.audio_url} preload="metadata" />}
                </div>
              )}

              {ttsAudit.length > 0 && (
                <div style={{ marginTop: 18 }}>
                  <h4 className="card-title" style={{ fontSize: 13 }}>
                    Audited VaaniGuard Voice Prompts ({ttsAudit[0].model})
                  </h4>
                  <p className="card-desc" style={{ marginBottom: 10 }}>
                    Generated live on Sarvam TTS &amp; audited with our Fourier analyzer.
                  </p>
                  <div style={{ display: "grid", gap: 8 }}>
                    {ttsAudit.map((item) => (
                      <div key={item.slug} className="stat-box" style={{ padding: "10px 12px" }}>
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                          <span className={`pill ${actionClass(item.action)}`}>
                            {item.language} · {item.action}
                          </span>
                          <span className="mono" style={{ fontSize: 10.5, color: "#8b94a7" }}>
                            SNR {item.spectral.snr_est_db.toFixed(1)} dB · {item.spectral.duration_s.toFixed(1)}s
                          </span>
                        </div>
                        <div style={{ fontSize: 12, color: "#cbd5e1", marginTop: 6 }}>&ldquo;{item.text}&rdquo;</div>
                        <audio controls src={item.audio_url} preload="metadata" />
                      </div>
                    ))}
                  </div>
                </div>
              )}
            </div>
          </div>
        )}
      </main>

      <footer className="footer">
        VaaniEval (MIT License) · Built for the Sarvam Year-End Hackathon (Open Initiative) · Real public CC-BY-4.0 datasets:
        sarvamai/indic-diarbench &amp; dianavdavidson/MUCS-Hinglish
      </footer>
    </div>
  );
}
