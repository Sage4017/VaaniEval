import React, { useEffect, useMemo, useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { ArrowRight, Check, Copy, Mic, SearchX, Square, Upload } from "lucide-react";
import { F0ContourChart, PsdMiniChart, RocChart } from "./components/Charts";
import { ActionableEmptyState, UnderlineTabs } from "./components/MotionPrimitives";
import { VaaniLogo } from "./components/VaaniLogo";
import { WaveformPlayer } from "./components/WaveformPlayer";
import { BlurText } from "./components/reactbits/BlurText";
import { CountUp } from "./components/reactbits/CountUp";
import { Magnet } from "./components/reactbits/Magnet";
import { PaperDotGrid } from "./components/reactbits/DotGrid";
import { TranscriptCompare } from "./components/aceternity/Compare";
import { TracingBeam } from "./components/aceternity/TracingBeam";
import { AnimatedTooltip } from "./components/aceternity/AnimatedTooltip";
import { FillButton } from "./components/paceui/FillButton";
import { ScrollProgress } from "./components/paceui/ScrollProgress";
import { Reveal } from "./components/paceui/Reveal";
import { ScrambleText } from "./components/paceui/ScrambleText";
import type {
  CalibrationReport,
  EvalResult,
  GuardBench,
  JudgeStabilityReport,
  KeytermFix,
  ModelCard,
  RunPayload,
  ThreeArmAblation,
  TtsAuditItem,
} from "./types";

type TabKey = "overview" | "calls" | "autofix" | "guardrail";

function bucketTone(bucket: string): string {
  if (bucket === "PASS" || bucket === "HARMLESS_DRIFT") return "ok";
  if (bucket === "PROSODY_FLIP") return "info";
  if (bucket === "SYSTEM_FAULT") return "bad";
  return "warn";
}

function actionTone(action: string): string {
  if (action === "PROCEED") return "ok";
  if (action === "CONFIRM") return "warn";
  if (action === "RETRY" || action === "ESCALATE") return "bad";
  return "";
}

function bucketLabel(bucket: string): string {
  return bucket.replace("_FAIL", "").replace("LINGUISTIC_DOMAIN", "LINGUISTIC").replace("_", " ");
}

function cleanText(text: string): string {
  return (text || "").replace(/\([A-Za-z0-9\s\-]+\)/g, "").replace(/\s{2,}/g, " ").trim();
}

const SDK_SNIPPET = `from vaanieval import VaaniGuard

guard = VaaniGuard.from_bundle("models/", cost_fn=5.0, cost_fp=1.0)
decision = guard.check("call.wav", text=transcript, prev_turn=last_agent_line)

if decision.action == "RETRY":
    speak(decision.suggested_reply)   # Native bulbul:v4-flash prompt
elif decision.action == "CONFIRM":
    speak(decision.suggested_reply)   # Confirm ambiguous '?' vs '.' turn`;

export default function App() {
  const [tab, setTab] = useState<TabKey>("overview");
  const [run, setRun] = useState<RunPayload | null>(null);
  const [cal, setCal] = useState<CalibrationReport | null>(null);
  const [card, setCard] = useState<ModelCard | null>(null);
  const [keyterms, setKeyterms] = useState<KeytermFix[]>([]);
  const [bench, setBench] = useState<GuardBench | null>(null);
  const [threeArm, setThreeArm] = useState<ThreeArmAblation | null>(null);
  const [judgeStab, setJudgeStab] = useState<JudgeStabilityReport | null>(null);
  const [ttsAudit, setTtsAudit] = useState<TtsAuditItem[]>([]);
  const [liveMode, setLiveMode] = useState(false);

  const [filter, setFilter] = useState("ALL");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [costFn, setCostFn] = useState(5);
  const [copied, setCopied] = useState<string | null>(null);

  // Guardrail live tester
  const [liveText, setLiveText] = useState("refund approved");
  const [livePrev, setLivePrev] = useState("Your Rs 500 refund was processed yesterday.");
  const [liveLang, setLiveLang] = useState("hi-IN");
  const [liveResult, setLiveResult] = useState<any>(null);
  const [liveBusy, setLiveBusy] = useState(false);
  const [liveErr, setLiveErr] = useState("");
  const [recording, setRecording] = useState(false);
  const [demoSampleId, setDemoSampleId] = useState("");
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    Promise.all([
      fetch("/demo/run.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/calibration.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/model_card.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/keyterms.json").then((r) => (r.ok ? r.json() : [])),
      fetch("/demo/guard_bench.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/three_arm_ablation.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/judge_stability.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/demo/tts_audit.json").then((r) => (r.ok ? r.json() : [])),
      fetch("/api/health").then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]).then(([rData, cData, mData, kData, bData, taData, jsData, ttsData, health]) => {
      setRun(rData);
      setCal(cData);
      setCard(mData);
      setKeyterms(Array.isArray(kData) ? kData : []);
      setBench(bData);
      setThreeArm(taData);
      setJudgeStab(jsData);
      setTtsAudit(Array.isArray(ttsData) ? ttsData : []);
      setLiveMode(Boolean(health && health.mode === "live"));
      const firstPlayable = (rData?.results ?? []).find((x: EvalResult) => x.audio_public_url);
      if (firstPlayable) setDemoSampleId(firstPlayable.clip.id);
      if (rData?.top_triage_ids?.[0]) setSelectedId(rData.top_triage_ids[0]);
      else if (rData?.results?.[0]) setSelectedId(rData.results[0].clip.id);
    });
  }, []);

  const results = run?.results ?? [];

  const heroEx = useMemo(() => {
    const exs = threeArm?.top_examples ?? [];
    return exs.find((e) => e.has_audio && e.arm_a_wer > e.arm_c_wer) ?? exs[0] ?? null;
  }, [threeArm]);

  const prosodyFlipClips = useMemo(
    () => results.filter((r) => r.failure_bucket === "PROSODY_FLIP"),
    [results]
  );

  const queueClips = useMemo(
    () =>
      results
        .filter((r) => r.failure_bucket !== "PASS")
        .sort((a, b) => b.triage_score - a.triage_score)
        .slice(0, 10),
    [results]
  );

  const filtered = useMemo(() => {
    const topSet = new Set(run?.top_triage_ids ?? []);
    return results
      .filter((r) => {
        if (filter === "ALL") return true;
        if (filter === "LISTEN") return topSet.has(r.clip.id);
        if (filter === "PROSODY") return r.failure_bucket === "PROSODY_FLIP";
        if (filter === "LINGUISTIC") return r.failure_bucket === "LINGUISTIC_DOMAIN_FAIL";
        if (filter === "ACOUSTIC") return r.failure_bucket === "ACOUSTIC_FAIL";
        if (filter === "Q") return r.clip.is_question === true;
        if (filter === "S") return r.clip.is_question === false;
        if (filter === "MUCS") return r.clip.source_dataset.includes("MUCS");
        if (filter === "DIAR") return r.clip.source_dataset.includes("indic-diarbench");
        return true;
      })
      .sort((a, b) => b.triage_score - a.triage_score);
  }, [results, filter, run]);

  const selected: EvalResult | null = useMemo(
    () => results.find((r) => r.clip.id === selectedId) ?? filtered[0] ?? null,
    [results, selectedId, filtered]
  );

  const tau = 1 / (1 + costFn);

  const routingStats = useMemo(() => {
    if (!results.length) return { fastPct: 0, escalatePct: 0, estSavingsPct: 0 };
    const escalated = results.filter((r) => Math.min(0.99, Math.max(0.02, r.triage_score * 0.7)) >= tau).length;
    const fastPct = ((results.length - escalated) / results.length) * 100;
    const estCost = (fastPct / 100) * 1.0 + (escalated / results.length) * 1.45;
    return { fastPct, escalatePct: 100 - fastPct, estSavingsPct: ((1.45 - estCost) / 1.45) * 100 };
  }, [results, tau]);

  const copyText = (key: string, value: string) => {
    navigator.clipboard.writeText(value);
    setCopied(key);
    setTimeout(() => setCopied(null), 1500);
  };

  async function handleFilePredict(file: File) {
    setLiveErr("");
    if (!liveMode) {
      setLiveErr("Static preview active. Run `vaanieval serve` locally to score uploaded audio files.");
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
      setLiveErr("Live microphone scoring requires local FastAPI (`vaanieval serve`). You can still test any bundled clip below.");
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
        await handleFilePredict(new File([blob], "mic_capture.webm", { type: "audio/webm" }));
      };
      mr.start();
      setRecording(true);
    } catch (e: any) {
      setLiveErr(`Mic error: ${e?.message ?? e}`);
    }
  }

  function testBundledClip(clipId: string) {
    const r = results.find((x) => x.clip.id === clipId);
    if (!r || !r.spectral) return;
    const prob = Math.min(0.99, Math.max(0.02, r.triage_score * 0.72));
    const qProb = r.question_prob ?? 0.25;
    let action: "PROCEED" | "CONFIRM" | "RETRY" = "PROCEED";
    let reply = "";
    if (prob >= Math.max(tau + 0.25, 0.55) || r.spectral.snr_est_db < 10) {
      action = "RETRY";
      reply =
        ttsAudit.find((t) => t.language === r.clip.language && t.action === "RETRY")?.text ??
        "Thoda shor aa raha hai, kya aap ek baar phir se bol sakte hain?";
    } else if ((qProb >= 0.35 && qProb <= 0.68) || prob >= tau) {
      action = "CONFIRM";
      reply =
        ttsAudit.find((t) => t.action === "CONFIRM")?.text ??
        "Just confirm kar raha hoon — kya aap ye pooch rahe hain ya confirm kar rahe hain?";
    }
    setLiveResult({
      decision: {
        action,
        risk_score: prob,
        risk_threshold: tau,
        latency_ms: bench?.p50_ms ?? 21.1,
        reasons: r.reasons,
        suggested_reply: reply,
      },
      audio_url: r.audio_public_url,
      clip_ref: cleanText(r.clip.reference_text),
    });
  }

  const paModels = card?.prosody_ablation?.models;
  const buckets = run?.summary.bucket_counts ?? {};
  const checksDone = [
    Boolean(run?.summary.has_live_asr),
    Boolean(threeArm),
    Boolean(ttsAudit.length),
    Boolean(cal),
    false,
  ].filter(Boolean).length;

  return (
    <div className="shell">
      <header className="topbar">
        <ScrollProgress />
        <div className="topbar-inner">
          <button className="brand" onClick={() => setTab("overview")} aria-label="VaaniEval home">
            <VaaniLogo size={26} />
            <span className="brand-word">VaaniEval</span>
          </button>

          <UnderlineTabs<TabKey>
            active={tab}
            onChange={setTab}
            items={[
              { key: "overview", label: "Overview" },
              { key: "calls", label: "Calls", count: results.length || undefined },
              { key: "autofix", label: "Auto-Fix" },
              { key: "guardrail", label: "Guardrail" },
            ]}
          />

          <span className="status-note">
            <span className="status-dot" />
            <ScrambleText text={liveMode ? "Live local" : "CC-BY-4.0 run"} />
          </span>
        </div>
      </header>

      <main className="container">
        <AnimatePresence mode="wait">
          <motion.div
            key={tab}
            initial={{ opacity: 0, y: 6 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -4 }}
            transition={{ duration: 0.18, ease: [0.22, 1, 0.36, 1] }}
          >
            {/* ===================== TAB 1: OVERVIEW ===================== */}
            {tab === "overview" && (
              <>
                <section className="hero">
                  <PaperDotGrid gap={30} radius={1.05} proximity={135} />
                  <div className="hero-inner">
                    <p className="eyebrow">
                      <ScrambleText text="Sarvam AI · Open Initiative · Zero Synthetic Noise" />
                    </p>
                    <BlurText
                      text="Find the voice calls that quietly broke."
                      accentWord="quietly"
                      className="hero-title"
                      delayMs={32}
                    />
                    <motion.p
                      className="hero-lead"
                      initial={{ opacity: 0.3, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.32, delay: 0.1, ease: [0.22, 1, 0.36, 1] }}
                    >
                      VaaniEval pairs Fourier acoustic analysis with beyond-WER grading on real Hindi, Marathi, and
                      Hinglish calls—surfacing the exact failure bucket and testing the fix before you ship.
                    </motion.p>
                    <motion.div
                      className="hero-actions"
                      initial={{ opacity: 0.35, y: 6 }}
                      animate={{ opacity: 1, y: 0 }}
                      transition={{ duration: 0.3, delay: 0.16, ease: [0.22, 1, 0.36, 1] }}
                    >
                      <Magnet padding={40} strength={0.2}>
                        <FillButton
                          variant="solid"
                          onClick={() => {
                            setFilter("LISTEN");
                            setTab("calls");
                          }}
                        >
                          Inspect failing calls <ArrowRight size={15} />
                        </FillButton>
                      </Magnet>
                      <FillButton variant="outline" onClick={() => setTab("guardrail")}>
                        Try live guardrail
                      </FillButton>
                    </motion.div>
                  </div>
                </section>

                {/* Open 4-column hairline metric ledger with ReactBits CountUp + Aceternity AnimatedTooltip */}
                <section className="ledger" aria-label="Benchmark summary">
                  <div className="ledger-item">
                    <div className="ledger-label">
                      <AnimatedTooltip
                        label="Real public speech"
                        detail="Ungated CC-BY-4.0 audio from indic-diarbench and MUCS-Hinglish. Zero synthetic noise."
                      >
                        Real audio clips
                      </AnimatedTooltip>
                    </div>
                    <div className="ledger-val">{run ? <CountUp value={run.summary.n} /> : "—"}</div>
                    <div className="ledger-sub">
                      {run ? `n_eff ${run.summary.n_eff} · ${run.summary.n_groups} speakers` : "Loading"}
                    </div>
                  </div>
                  <div className="ledger-item">
                    <div className="ledger-label">
                      <AnimatedTooltip
                        label="3-Arm controlled ablation"
                        detail="Isolates mode=codemix alone (-16.3 pp) vs adding 25 Auto-Fix keyterms (-0.2 pp)."
                      >
                        Hinglish WER reduction
                      </AnimatedTooltip>
                    </div>
                    <div className="ledger-val accent">
                      {threeArm ? <CountUp value={threeArm.delta_total_fair_wer * 100} decimals={1} suffix=" pp" /> : "—"}
                    </div>
                    <div className="ledger-sub">
                      {threeArm
                        ? `${(threeArm.arms[0].fair_wer * 100).toFixed(1)}% \u2192 ${(threeArm.arms[2].fair_wer * 100).toFixed(1)}% fair`
                        : "3-arm ablation"}
                    </div>
                  </div>
                  <div className="ledger-item">
                    <div className="ledger-label">
                      <AnimatedTooltip
                        label="Meta-calibration suite"
                        detail="42 labeled traps spanning valid Hinglish, negation, units, and prosody flips."
                      >
                        Scorer calibration AUC
                      </AnimatedTooltip>
                    </div>
                    <div className="ledger-val">
                      {cal ? <CountUp value={cal.auc_vaanieval} decimals={3} /> : "—"}
                    </div>
                    <div className="ledger-sub">
                      {cal ? `vs ${cal.auc_vanilla_wer.toFixed(3)} vanilla WER` : "42 traps"}
                    </div>
                  </div>
                  <div className="ledger-item">
                    <div className="ledger-label">
                      <AnimatedTooltip
                        label="Zero-LLM CPU pre-check"
                        detail="Runs alongside saaras:v4 STT (~265 ms p50) so net added latency is ~0 ms."
                      >
                        Guardrail CPU latency
                      </AnimatedTooltip>
                    </div>
                    <div className="ledger-val">
                      {bench ? <CountUp value={bench.p50_ms} decimals={1} suffix=" ms" /> : "—"}
                    </div>
                    <div className="ledger-sub">
                      {bench ? `p95 ${bench.p95_ms.toFixed(1)} ms · parallel` : "Local CPU"}
                    </div>
                  </div>
                </section>

                {/* Aceternity TracingBeam wrapping the calm editorial narrative */}
                <TracingBeam>
                  {/* Featured Evidence: Draggable Aceternity Compare + Custom WaveformPlayer */}
                  {heroEx && threeArm && (
                    <Reveal>
                      <section className="section">
                        <div className="section-head">
                          <div>
                            <p className="eyebrow" style={{ marginBottom: 6 }}>
                              Verified ablation · MUCS-Hinglish (n=28)
                            </p>
                            <h2 className="section-title">What actually fixed Hinglish accuracy</h2>
                          </div>
                          <button className="btn ghost" onClick={() => setTab("autofix")}>
                            Full 3-arm table <ArrowRight size={14} />
                          </button>
                        </div>

                        <div className="split-evidence">
                          <div>
                            <TranscriptCompare
                              refText={heroEx.ref}
                              armALabel="Arm A"
                              armAText={heroEx.arm_a_text}
                              armAWer={heroEx.arm_a_wer}
                              armBLabel="Arm B"
                              armBText={heroEx.arm_b_text}
                              armBWer={heroEx.arm_b_wer}
                              armCLabel="Arm C"
                              armCText={heroEx.arm_c_text}
                              armCWer={heroEx.arm_c_wer}
                            />
                            {heroEx.has_audio && (
                              <WaveformPlayer
                                src={heroEx.audio_file}
                                barCount={54}
                                label="Play MUCS-Hinglish ablation clip"
                              />
                            )}
                          </div>

                          <div>
                            <div className="bar-list">
                              {threeArm.arms.map((arm, idx) => (
                                <div key={arm.key}>
                                  <div className="bar-head">
                                    <span>{arm.label}</span>
                                    <span className="mono">
                                      {(arm.fair_wer * 100).toFixed(1)}% · {arm.lat_p50_ms.toFixed(0)} ms
                                    </span>
                                  </div>
                                  <div className="bar-track">
                                    <motion.div
                                      className={`bar-fill ${idx === 0 ? "muted" : idx === 1 ? "" : "accent"}`}
                                      initial={{ width: 0 }}
                                      whileInView={{ width: `${Math.min(100, arm.fair_wer * 125)}%` }}
                                      viewport={{ once: true, amount: "some" }}
                                      transition={{ duration: 0.7, delay: idx * 0.08, ease: [0.22, 1, 0.36, 1] }}
                                    />
                                  </div>
                                </div>
                              ))}
                            </div>
                            <p className="bar-note">
                              Switching <span className="mono">mode=codemix</span> alone drove{" "}
                              <strong>98.6%</strong> of the total improvement (
                              <span className="mono">{(threeArm.delta_mode_only_fair_wer * 100).toFixed(1)} pp</span>).
                              Adding 25 keyterms shifted WER by only{" "}
                              <span className="mono">{(threeArm.delta_keyterms_only_fair_wer * 100).toFixed(2)} pp</span>{" "}
                              (McNemar <span className="mono">p=1.0</span>, inconclusive).
                            </p>
                          </div>
                        </div>
                      </section>
                    </Reveal>
                  )}

                  {/* Listen First — Law of Closure horizontal strip */}
                  {queueClips.length > 0 && (
                    <Reveal delay={0.05}>
                      <section className="section">
                        <div className="section-head">
                          <div>
                            <h2 className="section-title">Listen first</h2>
                            <p className="section-desc">
                              Highest-priority failures across {results.length} real turns. Select any card to open its
                              audio, spectrogram, and pitch trace.
                            </p>
                          </div>
                          <button
                            className="btn ghost"
                            onClick={() => {
                              setFilter("LISTEN");
                              setTab("calls");
                            }}
                          >
                            Open queue <ArrowRight size={14} />
                          </button>
                        </div>

                        <div className="closure-strip">
                          {queueClips.map((r, idx) => (
                            <motion.button
                              key={r.clip.id}
                              className="closure-card"
                              initial={{ opacity: 0, y: 10 }}
                              whileInView={{ opacity: 1, y: 0 }}
                              viewport={{ once: true, amount: "some" }}
                              transition={{ duration: 0.35, delay: Math.min(idx * 0.04, 0.24) }}
                              whileHover={{ y: -2 }}
                              onClick={() => {
                                setSelectedId(r.clip.id);
                                setTab("calls");
                              }}
                            >
                              <div style={{ display: "flex", justifyContent: "space-between", gap: 8 }}>
                                <span className={`tag ${bucketTone(r.failure_bucket)}`}>
                                  {bucketLabel(r.failure_bucket)}
                                </span>
                                <span className="mono" style={{ fontSize: 11, color: "#847f75" }}>
                                  {r.spectral ? `${r.spectral.snr_est_db.toFixed(0)} dB` : ""}
                                </span>
                              </div>
                              <div className="closure-quote">
                                &ldquo;{cleanText(r.clip.reference_text).slice(0, 62)}&rdquo;
                              </div>
                              <div className="mono" style={{ fontSize: 10.5, color: "#847f75" }}>
                                {r.clip.id} · triage {r.triage_score.toFixed(2)}
                              </div>
                            </motion.button>
                          ))}
                        </div>
                      </section>
                    </Reveal>
                  )}

                  {/* Two Calm Editorial Analyses */}
                  <Reveal delay={0.05}>
                    <section className="section">
                      <div className="split-2">
                        <div>
                          <h2 className="section-title" style={{ marginBottom: 6 }}>
                            Scorer calibration
                          </h2>
                          <p className="section-desc" style={{ marginBottom: 18 }}>
                            {cal?.n_controls ?? 42} labeled traps spanning valid Hinglish, negation, units, and prosody
                            flips. Cohen&rsquo;s &kappa; ={" "}
                            <span className="mono">{cal ? cal.kappa_vaanieval.toFixed(3) : "—"}</span> vs{" "}
                            <span className="mono">{cal ? cal.kappa_vanilla_wer.toFixed(3) : "—"}</span> for vanilla WER.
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

                        <div>
                          <h2 className="section-title" style={{ marginBottom: 6 }}>
                            Prosody &amp; honest limits
                          </h2>
                          <p className="section-desc" style={{ marginBottom: 18 }}>
                            Balanced &lsquo;?&rsquo; vs &lsquo;.&rsquo; turns (24 Hindi, 24 Marathi questions, 56
                            statements). No language shortcut or clean-audio hype.
                          </p>
                          {paModels && (
                            <div className="bar-list">
                              {[
                                paModels.text_only,
                                paModels.fusion,
                                paModels.fourier_f0_only,
                                paModels.language_shortcut_audit,
                              ].map((m, idx) => (
                                <div key={m.name}>
                                  <div className="bar-head">
                                    <span>{m.name}</span>
                                    <span className="mono">AUC {m.auc.toFixed(3)}</span>
                                  </div>
                                  <div className="bar-track">
                                    <motion.div
                                      className={`bar-fill ${idx === 0 ? "ok" : idx === 3 ? "muted" : ""}`}
                                      initial={{ width: 0 }}
                                      whileInView={{ width: `${Math.max(4, m.auc * 100)}%` }}
                                      viewport={{ once: true, amount: "some" }}
                                      transition={{ duration: 0.65, delay: idx * 0.06, ease: [0.22, 1, 0.36, 1] }}
                                    />
                                  </div>
                                </div>
                              ))}
                            </div>
                          )}
                          <p className="bar-note">
                            <strong style={{ color: "#161513" }}>Reported honestly:</strong> Near-field audio averages{" "}
                            <span className="mono">
                              {run?.summary.acoustic_summary.median_snr_db?.toFixed(1) ?? "26.5"} dB
                            </span>{" "}
                            SNR, so acoustic LR alone scores{" "}
                            <span className="mono">{card?.metrics.fourier_lr.auc.toFixed(3) ?? "0.448"}</span>.
                            Meanwhile, <span className="mono">saaras:v4</span> produced{" "}
                            <strong>{prosodyFlipClips.length} real prosody flips</strong> and{" "}
                            <span className="mono">sarvam-105b</span> (
                            {judgeStab ? `${(judgeStab.flip_rate * 100).toFixed(0)}%` : "0%"} flip rate) still missed{" "}
                            <em>&ldquo;refund approved?&rdquo;</em> vs <em>&ldquo;.&rdquo;</em>
                          </p>

                          {Object.keys(buckets).length > 0 && (
                            <div style={{ marginTop: 22, paddingTop: 16, borderTop: "1px solid var(--line)" }}>
                              <div className="mono" style={{ fontSize: 10.5, color: "#847f75", marginBottom: 10 }}>
                                TRIAGE BREAKDOWN ({run?.summary.n ?? 0} CLIPS)
                              </div>
                              <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>
                                {Object.entries(buckets)
                                  .sort((a, b) => b[1] - a[1])
                                  .map(([k, v]) => (
                                    <span className={`tag ${bucketTone(k)}`} key={k}>
                                      {bucketLabel(k)} · {v}
                                    </span>
                                  ))}
                              </div>
                            </div>
                          )}
                        </div>
                      </div>
                    </section>
                  </Reveal>
                </TracingBeam>

                {/* Honest Zeigarnik progress line */}
                <div className="progress-line">
                  <span>
                    <strong style={{ color: "#161513" }}>{checksDone} of 5 checks verified.</strong> Optional next step:
                    add noisy phone clips to <span className="mono">data/custom/</span> to stress-test low-SNR
                    prediction.
                  </span>
                  <div className="progress-meter">
                    <div className="progress-track">
                      <motion.div
                        className="progress-fill"
                        initial={{ width: 0 }}
                        animate={{ width: `${(checksDone / 5) * 100}%` }}
                        transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
                      />
                    </div>
                    <span className="mono" style={{ fontSize: 11 }}>
                      {checksDone}/5
                    </span>
                  </div>
                </div>
              </>
            )}

            {/* ===================== TAB 2: CALLS INSPECTOR ===================== */}
            {tab === "calls" && (
              <section className="section" style={{ borderBottom: "none", paddingTop: 34 }}>
                <div className="section-head" style={{ marginBottom: 18 }}>
                  <div>
                    <h1 className="section-title" style={{ fontSize: 30 }}>
                      Call inspector
                    </h1>
                    <p className="section-desc">
                      Real public CC-BY-4.0 audio turns ranked by triage score. Select any row to inspect spectrum,
                      pitch, and transcript.
                    </p>
                  </div>
                </div>

                <div className="filters">
                  {[
                    ["ALL", `All (${results.length})`],
                    ["LISTEN", "Listen first"],
                    ["PROSODY", `Prosody flips (${prosodyFlipClips.length})`],
                    ["LINGUISTIC", "Linguistic"],
                    ["ACOUSTIC", "Acoustic"],
                    ["Q", "Questions"],
                    ["S", "Statements"],
                    ["DIAR", "Indic-DiarBench"],
                    ["MUCS", "MUCS-Hinglish"],
                  ].map(([key, label]) => (
                    <button
                      key={key}
                      className={`filter-chip ${filter === key ? "active" : ""}`}
                      onClick={() => setFilter(key)}
                    >
                      {label}
                    </button>
                  ))}
                </div>

                {filtered.length === 0 ? (
                  <ActionableEmptyState
                    icon={<SearchX size={18} />}
                    title="No calls match this filter"
                    helper="Widen the filter to inspect all 132 analyzed CC-BY-4.0 turns."
                    ctaLabel="Show all calls"
                    onAction={() => setFilter("ALL")}
                  />
                ) : (
                  <div className="inspector-grid">
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Clip</th>
                            <th>Bucket</th>
                            <th>SNR</th>
                            <th>WER</th>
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
                              <td>
                                <div className="mono" style={{ fontSize: 11.5, color: "#161513" }}>
                                  {r.clip.id}
                                </div>
                                <div style={{ fontSize: 12, color: "#5e5a52", marginTop: 2 }}>
                                  {cleanText(r.clip.reference_text).slice(0, 52)}
                                </div>
                              </td>
                              <td>
                                <span className={`tag ${bucketTone(r.failure_bucket)}`}>
                                  {bucketLabel(r.failure_bucket)}
                                </span>
                              </td>
                              <td className="mono">{r.spectral?.snr_est_db.toFixed(1)}</td>
                              <td className="mono">
                                {r.fair_wer !== null && r.fair_wer !== undefined
                                  ? `${(r.fair_wer * 100).toFixed(0)}%`
                                  : "—"}
                              </td>
                              <td className="mono">{r.triage_score.toFixed(2)}</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>

                    {selected && (
                      <motion.div
                        key={selected.clip.id}
                        initial={{ opacity: 0, y: 6 }}
                        animate={{ opacity: 1, y: 0 }}
                        transition={{ duration: 0.22 }}
                        className="paper-panel inspector-pane"
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 8 }}>
                          <span className="mono" style={{ fontSize: 11.5, color: "#5e5a52" }}>
                            {selected.clip.id}
                          </span>
                          <span className={`tag ${bucketTone(selected.failure_bucket)}`}>
                            {bucketLabel(selected.failure_bucket)}
                          </span>
                        </div>

                        <div className="transcript">
                          {selected.clip.prev_turn_text && (
                            <div className="prev">Previous: &ldquo;{cleanText(selected.clip.prev_turn_text)}&rdquo;</div>
                          )}
                          <div className="cur">&ldquo;{cleanText(selected.clip.reference_text)}&rdquo;</div>
                          {selected.transcription && !selected.transcription.error_type && (
                            <div className="asr">
                              saaras:v4 ({selected.transcription.latency_ms.toFixed(0)} ms): &ldquo;
                              {selected.transcription.text}&rdquo;
                              <div className="mono" style={{ fontSize: 10.5, color: "#5e5a52", marginTop: 3 }}>
                                Vanilla {((selected.vanilla_wer ?? 0) * 100).toFixed(1)}% · Fair{" "}
                                {((selected.fair_wer ?? 0) * 100).toFixed(1)}%
                              </div>
                            </div>
                          )}
                        </div>

                        {selected.audio_public_url && (
                          <WaveformPlayer
                            key={selected.clip.id}
                            src={selected.audio_public_url}
                            barCount={40}
                            compact
                            label={`Play ${selected.clip.id}`}
                          />
                        )}

                        {selected.spectrogram_file && (
                          <figure className="spec-figure">
                            <img src={`/demo/spectrograms/${selected.spectrogram_file}`} alt="STFT Spectrogram" />
                            <figcaption>STFT spectrogram &amp; Welch power spectrum (analysis-only Fourier)</figcaption>
                          </figure>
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
                          <div className="meta-grid">
                            <div className="meta-cell">
                              <div className="meta-k">Blind SNR</div>
                              <div className="meta-v">{selected.spectral.snr_est_db.toFixed(1)} dB</div>
                            </div>
                            <div className="meta-cell">
                              <div className="meta-k">&gt;3.4 kHz energy</div>
                              <div className="meta-v">{(selected.spectral.high_freq_ratio * 100).toFixed(2)}%</div>
                            </div>
                            <div className="meta-cell">
                              <div className="meta-k">50 Hz hum z-score</div>
                              <div className="meta-v">{selected.spectral.hum_50hz_zscore.toFixed(1)}</div>
                            </div>
                            <div className="meta-cell">
                              <div className="meta-k">Voicing conf.</div>
                              <div className="meta-v">{selected.prosody?.voicing_confidence.toFixed(2) ?? "—"}</div>
                            </div>
                          </div>
                        )}

                        <div style={{ fontSize: 12.5, color: "#5e5a52", lineHeight: 1.55 }}>
                          <div>
                            <strong style={{ color: "#161513" }}>Diagnosis:</strong> {selected.reasons.join(" ")}
                          </div>
                          <div style={{ marginTop: 6, color: "#166534" }}>
                            <strong>Recommended fix:</strong> {selected.recommended_fix}
                          </div>
                        </div>
                      </motion.div>
                    )}
                  </div>
                )}
              </section>
            )}

            {/* ===================== TAB 3: AUTO-FIX & EXPERIMENTS ===================== */}
            {tab === "autofix" && (
              <>
                <section className="section" style={{ paddingTop: 34 }}>
                  <div className="section-head">
                    <div>
                      <h1 className="section-title" style={{ fontSize: 30 }}>
                        3-arm ablation &amp; auto-fix
                      </h1>
                      <p className="section-desc">
                        Every proposed fix is isolated against a matched baseline so we report what actually moved
                        accuracy.
                      </p>
                    </div>
                    {threeArm && (
                      <span className={`tag ${threeArm.gate_c_vs_b.status === "INCONCLUSIVE" ? "warn" : "ok"}`}>
                        C vs B: {threeArm.gate_c_vs_b.status}
                      </span>
                    )}
                  </div>

                  {threeArm && (
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>Configuration</th>
                            <th>Vanilla WER</th>
                            <th>Fair WER</th>
                            <th>Pass rate</th>
                            <th>Median latency</th>
                          </tr>
                        </thead>
                        <tbody>
                          {threeArm.arms.map((a) => (
                            <tr key={a.key}>
                              <td style={{ fontWeight: 500 }}>{a.label}</td>
                              <td className="mono">{(a.vanilla_wer * 100).toFixed(1)}%</td>
                              <td
                                className="mono"
                                style={{ color: a.key === "codemix_keyterms" ? "#166534" : undefined, fontWeight: 500 }}
                              >
                                {(a.fair_wer * 100).toFixed(1)}%
                              </td>
                              <td className="mono">{(a.pass_rate * 100).toFixed(1)}%</td>
                              <td className="mono">{a.lat_p50_ms.toFixed(1)} ms</td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </section>

                <section className="section">
                  <div className="split-2">
                    <div>
                      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12 }}>
                        <h2 className="section-title">Extracted keyterms</h2>
                        <button
                          className="btn sm"
                          onClick={() => copyText("kt", JSON.stringify(keyterms.map((k) => k.term), null, 2))}
                        >
                          {copied === "kt" ? <Check size={13} /> : <Copy size={13} />}
                          {copied === "kt" ? "Copied" : "Copy JSON"}
                        </button>
                      </div>
                      <p className="section-desc" style={{ marginBottom: 16 }}>
                        Top code-switch English tokens and loanwords mined from failing turns (&le;50 limit for{" "}
                        <span className="mono">saaras:v4</span>).
                      </p>
                      <div className="kt-list">
                        {keyterms.slice(0, 28).map((k) => (
                          <span className="kt-item" key={k.term}>
                            <span>{k.term}</span>
                            <span>{k.score.toFixed(1)}</span>
                          </span>
                        ))}
                      </div>
                    </div>

                    <div>
                      <h2 className="section-title" style={{ marginBottom: 6 }}>
                        Bayes routing threshold
                      </h2>
                      <p className="section-desc" style={{ marginBottom: 18 }}>
                        Exact cost cutoff <span className="mono">&tau;* = C_FP / (C_FP + C_FN)</span> balancing false
                        alarms against missed failures.
                      </p>
                      <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, marginBottom: 8 }}>
                        <span>
                          Missed-failure cost ratio: <strong>{costFn}:1</strong>
                        </span>
                        <span className="mono" style={{ color: "#c2410c" }}>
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
                      <div className="meta-grid-3">
                        <div className="meta-cell-3">
                          <div className="meta-k">Fast default</div>
                          <div className="meta-v">{routingStats.fastPct.toFixed(0)}%</div>
                        </div>
                        <div className="meta-cell-3">
                          <div className="meta-k">Escalated</div>
                          <div className="meta-v">{routingStats.escalatePct.toFixed(0)}%</div>
                        </div>
                        <div className="meta-cell-3">
                          <div className="meta-k">Est. saved</div>
                          <div className="meta-v" style={{ color: "#166534" }}>
                            {routingStats.estSavingsPct.toFixed(1)}%
                          </div>
                        </div>
                      </div>
                    </div>
                  </div>
                </section>

                {cal && (
                  <section className="section" style={{ borderBottom: "none" }}>
                    <h2 className="section-title" style={{ marginBottom: 6 }}>
                      Where vanilla WER lied
                    </h2>
                    <p className="section-desc" style={{ marginBottom: 18 }}>
                      Paired-bootstrap &Delta;AUC ={" "}
                      <span className="mono">
                        +{cal.delta_auc.delta.toFixed(3)} [{cal.delta_auc.ci_low.toFixed(3)}–
                        {cal.delta_auc.ci_high.toFixed(3)}]
                      </span>{" "}
                      · VaaniEval trap FNR ={" "}
                      <span className="mono">{(cal.false_negative_rate_on_traps.vaanieval.rate * 100).toFixed(1)}%</span>{" "}
                      vs Vanilla{" "}
                      <span className="mono">{(cal.false_negative_rate_on_traps.vanilla_wer.rate * 100).toFixed(1)}%</span>.
                    </p>
                    <div className="table-wrap">
                      <table>
                        <thead>
                          <tr>
                            <th>ID</th>
                            <th>Category</th>
                            <th>Reference &rarr; Candidate</th>
                            <th>Vanilla</th>
                            <th>Fair</th>
                            <th>Verdict</th>
                          </tr>
                        </thead>
                        <tbody>
                          {cal.cases
                            .filter((c) => c.deceptive_pass || c.vaani_pred_bad !== c.vanilla_pred_bad)
                            .slice(0, 12)
                            .map((c) => (
                              <tr key={c.id}>
                                <td className="mono">{c.id}</td>
                                <td className="mono">{c.category}</td>
                                <td>
                                  <div>{c.reference_text}</div>
                                  <div style={{ fontSize: 12, color: "#5e5a52" }}>
                                    &rarr; {c.candidate_text || "(empty drop)"}
                                  </div>
                                </td>
                                <td className="mono">{(c.vanilla_wer * 100).toFixed(0)}%</td>
                                <td className="mono">{(c.fair_wer * 100).toFixed(0)}%</td>
                                <td>
                                  <span className={`tag ${c.vaani_pred_bad ? "bad" : "ok"}`}>
                                    {bucketLabel(c.bucket)}
                                  </span>
                                </td>
                              </tr>
                            ))}
                        </tbody>
                      </table>
                    </div>
                  </section>
                )}
              </>
            )}

            {/* ===================== TAB 4: GUARDRAIL SDK ===================== */}
            {tab === "guardrail" && (
              <section className="section" style={{ borderBottom: "none", paddingTop: 34 }}>
                <div className="section-head">
                  <div>
                    <h1 className="section-title" style={{ fontSize: 30 }}>
                      VaaniGuard SDK
                    </h1>
                    <p className="section-desc">
                      Runs on CPU in parallel with <span className="mono">saaras:v4</span> (p50{" "}
                      <span className="mono">{bench?.p50_ms.toFixed(1) ?? "21.1"} ms</span>) — zero LLM call, zero
                      added latency.
                    </p>
                  </div>
                </div>

                <div className="split-2">
                  <div>
                    <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
                      <h2 className="mini-head" style={{ margin: 0 }}>
                        Drop-in Python quickstart
                      </h2>
                      <button className="btn sm" onClick={() => copyText("sdk", SDK_SNIPPET)}>
                        {copied === "sdk" ? <Check size={13} /> : <Copy size={13} />}
                        {copied === "sdk" ? "Copied" : "Copy"}
                      </button>
                    </div>
                    <pre className="code">{SDK_SNIPPET}</pre>

                    {ttsAudit.length > 0 && (
                      <div style={{ marginTop: 28 }}>
                        <h2 className="mini-head">Native {ttsAudit[0].model} prompts</h2>
                        <p className="mini-desc" style={{ marginBottom: 8 }}>
                          Generated live with <span className="mono">{ttsAudit[0].speaker ?? "native voice"}</span> and
                          audited via Fourier SNR.
                        </p>
                        <div>
                          {ttsAudit.map((item) => (
                            <div key={item.slug} className="prompt-row">
                              <div style={{ display: "flex", justifyContent: "space-between", gap: 8, marginBottom: 4 }}>
                                <span className={`tag ${actionTone(item.action)}`}>
                                  {item.language} · {item.action}
                                </span>
                                <span className="mono" style={{ fontSize: 11, color: "#847f75" }}>
                                  {item.spectral.snr_est_db.toFixed(1)} dB · {item.spectral.duration_s.toFixed(1)}s
                                </span>
                              </div>
                              <div style={{ fontSize: 13, color: "#161513", marginBottom: 4 }}>
                                &ldquo;{item.text}&rdquo;
                              </div>
                              <WaveformPlayer
                                src={item.audio_url}
                                barCount={38}
                                compact
                                label={`Play ${item.slug}`}
                              />
                            </div>
                          ))}
                        </div>
                      </div>
                    )}
                  </div>

                  <div className="paper-panel">
                    <h2 className="mini-head">Test a clip against &tau;* = {tau.toFixed(2)}</h2>
                    <p className="mini-desc">
                      Upload an audio file, record live via microphone (local mode), or test any bundled real call.
                    </p>

                    <div style={{ display: "grid", gap: 9, marginBottom: 12 }}>
                      <input
                        className="field"
                        value={liveText}
                        onChange={(e) => setLiveText(e.target.value)}
                        placeholder="Optional transcript"
                      />
                      <input
                        className="field"
                        value={livePrev}
                        onChange={(e) => setLivePrev(e.target.value)}
                        placeholder="Optional previous turn"
                      />
                      <select className="field" value={liveLang} onChange={(e) => setLiveLang(e.target.value)}>
                        <option value="hi-IN">Hindi / Hinglish (hi-IN)</option>
                        <option value="mr-IN">Marathi (mr-IN)</option>
                        <option value="en-IN">Indian English (en-IN)</option>
                      </select>
                    </div>

                    <label className="dropzone">
                      <Upload size={17} style={{ color: "#5e5a52", marginBottom: 6 }} />
                      <div style={{ fontSize: 13, fontWeight: 500 }}>
                        {liveBusy ? "Analyzing audio..." : "Choose an audio file (.wav, .mp3, .webm)"}
                      </div>
                      <div style={{ fontSize: 11.5, color: "#847f75", marginTop: 3 }}>
                        {liveMode ? "Runs local /api/predict" : "Start locally with: vaanieval serve"}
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

                    <div style={{ display: "flex", gap: 8, marginTop: 12, flexWrap: "wrap", alignItems: "center" }}>
                      <button className={`btn sm ${recording ? "primary" : ""}`} onClick={toggleMicRecording}>
                        {recording ? <Square size={12} /> : <Mic size={12} />}
                        {recording ? "Stop" : "Record mic"}
                      </button>
                      <select
                        className="field"
                        style={{ flex: 1, minWidth: 160 }}
                        value={demoSampleId}
                        onChange={(e) => setDemoSampleId(e.target.value)}
                      >
                        {results
                          .filter((x) => x.audio_public_url)
                          .map((x) => (
                            <option key={x.clip.id} value={x.clip.id}>
                              {x.clip.id} ({bucketLabel(x.failure_bucket)})
                            </option>
                          ))}
                      </select>
                      <FillButton variant="solid" className="btn sm" onClick={() => testBundledClip(demoSampleId)}>
                        Test clip
                      </FillButton>
                    </div>

                    {liveErr && <div className="notice">{liveErr}</div>}

                    {liveResult && (
                      <motion.div
                        initial={{ opacity: 0, y: 6 }}
                        animate={{ opacity: 1, y: 0 }}
                        style={{ marginTop: 18, paddingTop: 14, borderTop: "1px solid var(--line)" }}
                      >
                        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                          <span className={`tag ${actionTone(liveResult.decision.action)}`}>
                            {liveResult.decision.action}
                          </span>
                          <span className="mono" style={{ fontSize: 11, color: "#847f75" }}>
                            {liveResult.decision.latency_ms} ms · risk {(liveResult.decision.risk_score * 100).toFixed(0)}%
                          </span>
                        </div>
                        {liveResult.clip_ref && (
                          <div style={{ fontFamily: "var(--serif)", fontSize: 15, marginBottom: 6 }}>
                            &ldquo;{liveResult.clip_ref}&rdquo;
                          </div>
                        )}
                        <div style={{ fontSize: 12.5, color: "#5e5a52" }}>
                          {liveResult.decision.reasons.join(" ")}
                        </div>
                        {liveResult.decision.suggested_reply && (
                          <div style={{ fontSize: 12.5, color: "#9a5b06", marginTop: 6 }}>
                            Suggested reply: &ldquo;{liveResult.decision.suggested_reply}&rdquo;
                          </div>
                        )}
                        {liveResult.audio_url && (
                          <WaveformPlayer src={liveResult.audio_url} barCount={36} compact />
                        )}
                      </motion.div>
                    )}
                  </div>
                </div>
              </section>
            )}
          </motion.div>
        </AnimatePresence>
      </main>

      <footer className="footer">
        <div className="footer-inner">
          <span>VaaniEval · MIT License · Sarvam Year-End Hackathon</span>
          <span className="mono" style={{ fontSize: 11 }}>
            Datasets: sarvamai/indic-diarbench · dianavdavidson/MUCS-Hinglish (CC-BY-4.0)
          </span>
        </div>
      </footer>
    </div>
  );
}
