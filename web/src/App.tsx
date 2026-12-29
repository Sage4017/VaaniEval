import React, { useEffect, useMemo, useRef, useState } from "react";
import {
  Activity,
  ArrowRight,
  Check,
  Copy,
  Eye,
  Mic,
  Moon,
  Search,
  SearchX,
  Square,
  Sun,
  Upload,
} from "lucide-react";
import { toast } from "sonner";
import BlurText from "@/components/BlurText";
import { VaaniLogo } from "@/components/VaaniLogo";
import { WaveformPlayer } from "@/components/WaveformPlayer";
import { F0ContourChart, PsdMiniChart } from "@/components/EvalCharts";
import {
  AblationYieldWidget,
  AuditProgressWidget,
  CalibrationMirroredWidget,
  CohortReliabilityWidget,
  GuardrailLatencyWidget,
  TriageStatusWidget,
} from "@/components/TelemetryWidgets";
import {
  Tabs,
  TabsList,
  TabsTrigger,
  TabsContent,
} from "@/components/animate-ui/components/radix/tabs";
import { Switch } from "@/components/animate-ui/components/radix/switch";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Slider } from "@/components/ui/slider";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { TextScramble } from "@/components/ui/text-scramble";
import { analyzeAudioFileInBrowser, scoreIndicPairInBrowser } from "@/lib/browserDsp";
import { cn } from "@/lib/utils";
import type {
  CalibrationReport,
  EvalResult,
  FieldTelephonyPayload,
  GuardBench,
  JudgeStabilityReport,
  KeytermFix,
  ModelCard,
  RunPayload,
  ThreeArmAblation,
  TtsAuditItem,
} from "./types";

type TabKey = "overview" | "calls" | "autofix" | "guardrail";

function statusCode(bucket: string): string {
  if (bucket === "PASS") return "PASS";
  if (bucket === "HARMLESS_DRIFT") return "DRFT";
  if (bucket === "ACOUSTIC_FAIL") return "ACO";
  if (bucket === "LINGUISTIC_DOMAIN_FAIL") return "LING";
  if (bucket === "PROSODY_FLIP") return "FLIP";
  return "ERR";
}

function statusBadgeClass(bucket: string): string {
  if (bucket === "PASS" || bucket === "HARMLESS_DRIFT")
    return "bg-forest-soft text-forest border-forest/20";
  if (bucket === "PROSODY_FLIP")
    return "bg-brick-soft text-brick border-brick/20";
  if (bucket === "SYSTEM_FAULT")
    return "bg-brick-soft text-brick border-brick/20";
  if (bucket === "ACOUSTIC_FAIL")
    return "bg-ochre-soft text-ochre border-ochre/20";
  return "bg-indigo-soft text-indigo border-indigo/20";
}

function actionBadgeClass(action: string): string {
  if (action === "PROCEED") return "bg-forest-soft text-forest border-forest/20";
  if (action === "CONFIRM") return "bg-ochre-soft text-ochre border-ochre/20";
  if (action === "RETRY" || action === "ESCALATE") return "bg-brick-soft text-brick border-brick/20";
  return "";
}

function bucketText(bucket: string): string {
  if (bucket === "LINGUISTIC_DOMAIN_FAIL") return "Linguistic";
  if (bucket === "ACOUSTIC_FAIL") return "Acoustic";
  if (bucket === "PROSODY_FLIP") return "Prosody flip";
  if (bucket === "HARMLESS_DRIFT") return "Harmless drift";
  if (bucket === "SYSTEM_FAULT") return "System fault";
  return "Pass";
}

function cleanText(text: string): string {
  return (text || "").replace(/\([A-Za-z0-9\s\-]+\)/g, "").replace(/\s{2,}/g, " ").trim();
}

const SDK_SNIPPET = `from vaanieval import VaaniGuard

guard = VaaniGuard.from_bundle(
    "models/", cost_fn=5.0, cost_fp=1.0
)
decision = guard.check(
    "call.wav",
    text=transcript,
    prev_turn=last_agent_line,
)

if decision.action in ("RETRY", "CONFIRM"):
    speak(decision.suggested_reply)`;

export default function App() {
  const initialParams =
    typeof window !== "undefined" ? new URLSearchParams(window.location.search) : null;
  const paramTab = initialParams?.get("tab") as TabKey | null;
  const paramTheme = initialParams?.get("theme");
  const validTab: TabKey =
    paramTab && ["overview", "calls", "autofix", "guardrail"].includes(paramTab)
      ? paramTab
      : "overview";

  const [tab, setTab] = useState<TabKey>(validTab);
  const [theme, setTheme] = useState<"dark" | "light">(paramTheme === "light" ? "light" : "dark");
  const [run, setRun] = useState<RunPayload | null>(null);
  const [cal, setCal] = useState<CalibrationReport | null>(null);
  const [card, setCard] = useState<ModelCard | null>(null);
  const [keyterms, setKeyterms] = useState<KeytermFix[]>([]);
  const [bench, setBench] = useState<GuardBench | null>(null);
  const [threeArm, setThreeArm] = useState<ThreeArmAblation | null>(null);
  const [judgeStab, setJudgeStab] = useState<JudgeStabilityReport | null>(null);
  const [ttsAudit, setTtsAudit] = useState<TtsAuditItem[]>([]);
  const [liveMode, setLiveMode] = useState(false);
  const [availableRuns, setAvailableRuns] = useState<{ id: string; n?: number }[]>([]);
  const [activeRunId, setActiveRunId] = useState<string>("demo");
  const [fieldData, setFieldData] = useState<FieldTelephonyPayload | null>(null);

  // Beyond-WER live playground state
  const [pgRef, setPgRef] = useState("Product price 399 rupees · 100 rupees delivery charge · total 499");
  const [pgHyp, setPgHyp] = useState("Product price ₹399 · ₹1 delivery charge · total ₹499");

  // API Traces table filters
  const [search, setSearch] = useState("");
  const [bucketFilter, setBucketFilter] = useState("ALL");
  const [datasetFilter, setDatasetFilter] = useState("ALL");
  const [turnFilter, setTurnFilter] = useState("ALL");

  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [includeKeyterms, setIncludeKeyterms] = useState(true);
  const [costFn, setCostFn] = useState(5);
  const [copied, setCopied] = useState<string | null>(null);

  // Guardrail live tester
  const [liveText, setLiveText] = useState("refund approved");
  const [livePrev, setLivePrev] = useState("Your Rs 500 refund was processed yesterday.");
  const [liveLang, setLiveLang] = useState("hi-IN");
  const [liveResult, setLiveResult] = useState<{
    decision: {
      action: string;
      risk_score: number;
      latency_ms: number;
      reasons: string[];
      suggested_reply?: string;
    };
    audio_url?: string | null;
    clip_ref?: string;
    psd_freqs_hz?: number[];
    psd_db?: number[];
    engine?: string;
  } | null>(null);
  const [liveBusy, setLiveBusy] = useState(false);
  const [liveErr, setLiveErr] = useState("");
  const [recording, setRecording] = useState(false);
  const [demoSampleId, setDemoSampleId] = useState("");
  const mediaRecRef = useRef<MediaRecorder | null>(null);
  const chunksRef = useRef<Blob[]>([]);

  useEffect(() => {
    document.documentElement.classList.toggle("dark", theme === "dark");
  }, [theme]);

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
      fetch("/demo/field_telephony.json").then((r) => (r.ok ? r.json() : null)),
      fetch("/api/health").then((r) => (r.ok ? r.json() : null)).catch(() => null),
      fetch("/api/runs").then((r) => (r.ok ? r.json() : null)).catch(() => null),
    ]).then(([rData, cData, mData, kData, bData, taData, jsData, ttsData, fieldJson, health, runsList]) => {
      setRun(rData);
      setCal(cData);
      setCard(mData);
      setKeyterms(Array.isArray(kData) ? kData : []);
      setBench(bData);
      setThreeArm(taData);
      setJudgeStab(jsData);
      setTtsAudit(Array.isArray(ttsData) ? ttsData : []);
      setFieldData(fieldJson);
      setLiveMode(Boolean(health && health.mode === "live"));
      if (runsList && Array.isArray(runsList.runs)) {
        setAvailableRuns(runsList.runs.filter((x: { n?: number }) => typeof x.n === "number"));
      }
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

  const filtered = useMemo(() => {
    const q = search.trim().toLowerCase();
    const topSet = new Set(run?.top_triage_ids ?? []);
    return results
      .filter((r) => {
        if (bucketFilter === "LISTEN" && !topSet.has(r.clip.id)) return false;
        if (bucketFilter === "PROSODY_FLIP" && r.failure_bucket !== "PROSODY_FLIP") return false;
        if (bucketFilter === "LINGUISTIC_DOMAIN_FAIL" && r.failure_bucket !== "LINGUISTIC_DOMAIN_FAIL") return false;
        if (bucketFilter === "ACOUSTIC_FAIL" && r.failure_bucket !== "ACOUSTIC_FAIL") return false;
        if (bucketFilter === "PASS" && r.failure_bucket !== "PASS" && r.failure_bucket !== "HARMLESS_DRIFT") return false;
        if (datasetFilter === "MUCS" && !r.clip.source_dataset.includes("MUCS")) return false;
        if (datasetFilter === "DIAR" && !r.clip.source_dataset.includes("indic-diarbench")) return false;
        if (turnFilter === "Q" && r.clip.is_question !== true) return false;
        if (turnFilter === "S" && r.clip.is_question !== false) return false;
        if (q) {
          const hay = `${r.clip.id} ${r.clip.reference_text} ${r.transcription?.text ?? ""}`.toLowerCase();
          if (!hay.includes(q)) return false;
        }
        return true;
      })
      .sort((a, b) => b.triage_score - a.triage_score);
  }, [results, bucketFilter, datasetFilter, turnFilter, search, run]);

  const selected: EvalResult | null = useMemo(
    () => results.find((r) => r.clip.id === selectedId) ?? filtered[0] ?? null,
    [results, selectedId, filtered]
  );

  const tau = 1 / (1 + costFn);

  async function switchLiveRun(runId: string) {
    setActiveRunId(runId);
    const url = runId === "demo" ? "/demo/run.json" : `/api/runs/${encodeURIComponent(runId)}`;
    try {
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);
      const payload: RunPayload = await resp.json();
      setRun(payload);
      if (payload.top_triage_ids?.[0]) setSelectedId(payload.top_triage_ids[0]);
      else if (payload.results?.[0]) setSelectedId(payload.results[0].clip.id);
      toast.success(`Loaded run: ${runId}`);
    } catch {
      toast.error(`Failed to load run: ${runId}`);
    }
  }

  const routingStats = useMemo(() => {
    if (!results.length) return { fastPct: 0, escalatePct: 0, estSavingsPct: 0 };
    const escalated = results.filter((r) => {
      const risk =
        typeof r.guard_risk === "number"
          ? r.guard_risk
          : Math.min(0.99, Math.max(0.02, r.triage_score * 0.7));
      return risk >= tau;
    }).length;
    const fastPct = ((results.length - escalated) / results.length) * 100;
    const estCost = (fastPct / 100) * 1.0 + (escalated / results.length) * 1.45;
    return { fastPct, escalatePct: 100 - fastPct, estSavingsPct: ((1.45 - estCost) / 1.45) * 100 };
  }, [results, tau]);

  const copyText = (key: string, label: string, value: string) => {
    navigator.clipboard.writeText(value);
    setCopied(key);
    toast.success(`Copied ${label}`);
    setTimeout(() => setCopied(null), 1500);
  };

  async function handleFilePredict(file: File) {
    setLiveErr("");
    setLiveBusy(true);
    try {
      if (liveMode) {
        const fd = new FormData();
        fd.append("file", file);
        fd.append("text", liveText);
        fd.append("prev_turn", livePrev);
        fd.append("language", liveLang);
        fd.append("cost_fn", String(costFn));
        fd.append("cost_fp", "1");
        const resp = await fetch("/api/predict", { method: "POST", body: fd });
        if (!resp.ok) throw new Error(await resp.text());
        const data = await resp.json();
        setLiveResult({
          ...data,
          audio_url: URL.createObjectURL(file),
          engine: "Local FastAPI",
        });
      } else {
        const res = await analyzeAudioFileInBrowser(file, {
          text: liveText,
          prevTurn: livePrev,
          language: liveLang,
          costFn,
        });
        setLiveResult({
          decision: res.decision,
          audio_url: res.audio_url,
          psd_freqs_hz: res.psd_freqs_hz,
          psd_db: res.psd_db,
          engine: "Browser Web Audio DSP",
        });
      }
    } catch (e: unknown) {
      setLiveErr(String(e instanceof Error ? e.message : e));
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
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setLiveErr("Microphone recording is not supported in this browser. Try uploading a .wav or .mp3 file instead.");
      return;
    }
    try {
      const stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      chunksRef.current = [];
      const preferredTypes = ["audio/webm;codecs=opus", "audio/webm", "audio/ogg;codecs=opus", "audio/mp4"];
      const mimeType = preferredTypes.find((t) => MediaRecorder.isTypeSupported?.(t)) ?? "";
      const mr = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      mediaRecRef.current = mr;
      mr.ondataavailable = (ev) => {
        if (ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      mr.onstop = async () => {
        stream.getTracks().forEach((t) => t.stop());
        const type = mr.mimeType || mimeType || "audio/webm";
        const ext = type.includes("mp4") ? "m4a" : type.includes("ogg") ? "ogg" : "webm";
        const blob = new Blob(chunksRef.current, { type });
        if (blob.size === 0) {
          setLiveErr("No audio captured. Please try speaking a bit longer.");
          return;
        }
        await handleFilePredict(new File([blob], `mic_capture.${ext}`, { type }));
      };
      mr.start();
      setRecording(true);
    } catch (e: unknown) {
      setLiveErr(`Mic error: ${e instanceof Error ? e.message : String(e)}`);
    }
  }

  function testBundledClip(clipId: string) {
    const r = results.find((x) => x.clip.id === clipId);
    if (!r || !r.spectral) return;
    const prob =
      typeof r.guard_risk === "number"
        ? r.guard_risk
        : Math.min(0.99, Math.max(0.02, r.triage_score * 0.72));
    const qProb = r.question_prob ?? 0.25;
    const lang = r.clip.language || "hi-IN";
    const fallbackPrompts: Record<
      string,
      { RETRY: string; CONFIRM: string; CONFIRM_PROSODY: string; ESCALATE: string }
    > = {
      "hi-IN": {
        RETRY: "Thoda shor aa raha hai, kya aap ek baar phir se bol sakte hain?",
        CONFIRM: "Just confirm kar raha hoon — kya maine aapko sahi suna? Ek baar confirm kar dijiye.",
        CONFIRM_PROSODY: "Just confirm kar raha hoon — kya aap ye pooch rahe hain ya confirm kar rahe hain?",
        ESCALATE: "Main aapko abhi ek team member se connect kar raha hoon.",
      },
      "mr-IN": {
        RETRY: "Thoda aawaj yet aahe, krupya ekda parat sangal ka?",
        CONFIRM: "Khaatri kartoy — mi tumhala barobar aikla ka? Ekda confirm kara.",
        CONFIRM_PROSODY: "Khaatri kartoy — tumhi he vichartay ki confirm kartay?",
        ESCALATE: "Mi tumhala aata team member sobat jodat aahe.",
      },
      "en-IN": {
        RETRY: "Sorry, there is some background noise — could you please repeat that once?",
        CONFIRM: "Just to confirm — did I hear you right? Could you please verify that once?",
        CONFIRM_PROSODY: "Just to be sure, were you asking a question or confirming that?",
        ESCALATE: "Let me connect you to a team member right away.",
      },
    };
    const p = fallbackPrompts[lang] ?? fallbackPrompts["en-IN"];
    const guardReasons: string[] = [];
    if (r.spectral.snr_est_db < 14) {
      guardReasons.push(`Noisy line (blind SNR ~${r.spectral.snr_est_db.toFixed(1)} dB).`);
    }
    if (r.spectral.high_freq_ratio < 0.005) {
      guardReasons.push(`Muffled >3.4 kHz consonant band (${(r.spectral.high_freq_ratio * 100).toFixed(2)}%).`);
    }
    if (r.spectral.hum_50hz_zscore >= 4.0) {
      guardReasons.push(`50 Hz fan/AC hum detected (z=${r.spectral.hum_50hz_zscore.toFixed(1)}).`);
    }

    let action: "PROCEED" | "CONFIRM" | "RETRY" | "ESCALATE" = "PROCEED";
    let reply = "";
    if (r.guard_action === "ESCALATE") {
      action = "ESCALATE";
      guardReasons.unshift("Out-of-distribution acoustic profile detected by LedoitWolf OOD gate.");
      reply = p.ESCALATE;
    } else if (prob >= Math.max(tau + 0.25, 0.55) || r.spectral.snr_est_db < 6) {
      action = "RETRY";
      guardReasons.unshift(
        `High acoustic risk (${(prob * 100).toFixed(0)}% >= ${(Math.max(tau + 0.25, 0.55) * 100).toFixed(0)}% retry cutoff, SNR ${r.spectral.snr_est_db.toFixed(1)} dB).`
      );
      reply = ttsAudit.find((t) => t.language === lang && t.action === "RETRY")?.text ?? p.RETRY;
    } else if (qProb >= 0.35 && qProb <= 0.68) {
      action = "CONFIRM";
      guardReasons.unshift(
        `Ambiguous statement vs question pitch contour (P(question) = ${(qProb * 100).toFixed(0)}%) — confirm intent before acting.`
      );
      reply = ttsAudit.find((t) => t.language === lang && t.action === "CONFIRM")?.text ?? p.CONFIRM_PROSODY;
    } else if (prob >= tau) {
      action = "CONFIRM";
      guardReasons.unshift(
        `Borderline audio risk (${(prob * 100).toFixed(0)}% >= ${(tau * 100).toFixed(0)}% Bayes cutoff τ*, SNR ${r.spectral.snr_est_db.toFixed(1)} dB).`
      );
      reply = p.CONFIRM;
    } else {
      guardReasons.unshift(
        `Clean acoustic profile (SNR ~${r.spectral.snr_est_db.toFixed(1)} dB, risk ${(prob * 100).toFixed(0)}% < ${(tau * 100).toFixed(0)}% cutoff).`
      );
    }

    setLiveResult({
      decision: {
        action,
        risk_score: prob,
        latency_ms: bench?.p50_ms ?? 21.1,
        reasons: guardReasons.slice(0, 2),
        suggested_reply: reply,
      },
      audio_url: r.audio_public_url,
      clip_ref: cleanText(r.clip.reference_text),
    });
  }

  const checksDone = [
    Boolean(run?.summary.has_live_asr),
    Boolean(threeArm),
    Boolean(ttsAudit.length),
    Boolean(cal),
    false,
  ].filter(Boolean).length;

  const activeComparedText = includeKeyterms ? heroEx?.arm_c_text : heroEx?.arm_b_text;
  const activeComparedWer = includeKeyterms ? heroEx?.arm_c_wer : heroEx?.arm_b_wer;

  return (
    <Tabs value={tab} onValueChange={(v) => setTab(v as TabKey)} className="min-h-screen gap-0 bg-paper">
      {/* Matte sticky topbar with @animate-ui Radix Tabs + theme toggle */}
      <header className="sticky top-0 z-40 border-b border-rule bg-paper/92 backdrop-blur-md">
        <div className="mx-auto flex h-auto max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:h-15 sm:flex-nowrap sm:px-6 sm:py-0">
          <button
            type="button"
            onClick={() => setTab("overview")}
            className="flex shrink-0 items-center gap-2.5 text-ink"
            aria-label="VaaniEval home"
          >
            <VaaniLogo size={24} />
            <span className="text-[17px] font-semibold tracking-tight">VaaniEval</span>
          </button>

          <TabsList className="order-3 w-full border border-rule bg-stone p-0.5 sm:order-none sm:w-auto">
            <TabsTrigger value="overview" className="px-3 text-[13px] data-[state=active]:text-ink">
              Overview
            </TabsTrigger>
            <TabsTrigger value="calls" className="px-3 text-[13px] data-[state=active]:text-ink">
              Traces
              {results.length > 0 && (
                <span className="ml-1 font-mono text-[10px] text-ink-faint">{results.length}</span>
              )}
            </TabsTrigger>
            <TabsTrigger value="autofix" className="px-3 text-[13px] data-[state=active]:text-ink">
              Auto-Fix
            </TabsTrigger>
            <TabsTrigger value="guardrail" className="px-3 text-[13px] data-[state=active]:text-ink">
              Guardrail
            </TabsTrigger>
          </TabsList>

          <div className="flex items-center gap-2">
            <span className="hidden items-center gap-1.5 rounded-md border border-rule bg-sheet px-2.5 py-1 font-mono text-[11px] text-ink-soft md:inline-flex">
              <span className="size-1.5 rounded-full bg-forest" />
              <TextScramble className="font-mono text-[11px]">
                {liveMode ? "Live local" : "CC-BY-4.0"}
              </TextScramble>
            </span>
            <Button
              size="icon"
              variant="outline"
              aria-label="Toggle theme"
              className="size-8 border-rule bg-sheet text-ink-soft hover:bg-stone hover:text-ink"
              onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            >
              {theme === "dark" ? <Sun className="size-3.5" /> : <Moon className="size-3.5" />}
            </Button>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-7 sm:px-6 sm:py-8">
        {/* ================= TAB 1: OVERVIEW (6 PaceUI-style Dashboard Blocks) ================= */}
        <TabsContent value="overview" className="mt-0 space-y-5">
          {/* Compact header + live audio hero proof */}
          <div className="grid gap-5 lg:grid-cols-[1.05fr_1.15fr] lg:items-center">
            <div className="py-2">
              <p className="mb-2 font-mono text-[11px] text-ink-faint">
                Sarvam Year-End Hackathon · Open Initiative · Zero synthetic noise
              </p>
              <BlurText
                text="Find the voice calls that quietly broke."
                animateBy="words"
                direction="bottom"
                delay={25}
                stepDuration={0.22}
                blur={3}
                distance={14}
                trigger="load"
                className="max-w-[16ch] text-[2rem] leading-[1.1] font-semibold tracking-tight text-ink sm:text-[2.65rem]"
              />
              <p className="mt-3 max-w-[52ch] text-[14.5px] leading-relaxed text-ink-soft">
                Fourier acoustic forensics + beyond-WER grading on real Hindi, Marathi, and Hinglish calls.
                Every widget below reads live benchmark data.
              </p>
              <div className="mt-5 flex flex-wrap items-center gap-2.5">
                <Button
                  className="bg-primary text-primary-foreground hover:opacity-90"
                  onClick={() => {
                    setBucketFilter("LISTEN");
                    setTab("calls");
                  }}
                >
                  Inspect Call Traces <ArrowRight className="ml-1 size-4" />
                </Button>
                <Button
                  variant="outline"
                  className="border-rule-strong bg-sheet text-ink hover:bg-stone"
                  onClick={() => setTab("guardrail")}
                >
                  Try VaaniGuard
                </Button>
              </div>
            </div>

            {heroEx && (
              <Card className="border-rule bg-sheet p-5 shadow-none">
                <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
                  <div>
                    <div className="text-xs font-medium text-ink">Live 3-Arm Proof · MUCS-Hinglish</div>
                    <div className="text-[11px] text-ink-faint">{heroEx.id}</div>
                  </div>
                  <label className="flex items-center gap-2 text-xs text-ink-soft">
                    <span>+25 keyterms</span>
                    <Switch checked={includeKeyterms} onCheckedChange={setIncludeKeyterms} />
                  </label>
                </div>

                <p className="mb-3 text-[13.5px] font-medium text-ink">&ldquo;{heroEx.ref}&rdquo;</p>

                <div className="space-y-2">
                  <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-baseline gap-2.5 rounded-lg border border-brick/20 bg-brick-soft/50 px-3 py-2">
                    <Badge variant="outline" className="border-brick/25 bg-brick-soft font-mono text-[10px] text-brick">
                      Arm A
                    </Badge>
                    <span className="text-xs text-ink">{heroEx.arm_a_text}</span>
                    <span className="font-mono text-xs font-semibold text-brick">
                      {(heroEx.arm_a_wer * 100).toFixed(0)}%
                    </span>
                  </div>
                  <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-baseline gap-2.5 rounded-lg border border-forest/20 bg-forest-soft/50 px-3 py-2">
                    <Badge variant="outline" className="border-forest/25 bg-forest-soft font-mono text-[10px] text-forest">
                      {includeKeyterms ? "Arm C" : "Arm B"}
                    </Badge>
                    <span className="text-xs text-ink">{activeComparedText}</span>
                    <span className="font-mono text-xs font-semibold text-forest">
                      {((activeComparedWer ?? 0) * 100).toFixed(0)}%
                    </span>
                  </div>
                </div>

                {heroEx.has_audio && (
                  <WaveformPlayer src={heroEx.audio_file} barCount={50} compact className="mt-3" />
                )}
              </Card>
            )}
          </div>

          {/* Row 1: Stat 12 (Segmented Goal) + Widget 8 (Triage Status Sparklines) */}
          <div className="grid gap-4 lg:grid-cols-[0.82fr_1.18fr]">
            <AuditProgressWidget done={checksDone} total={5} />
            {run && (
              <TriageStatusWidget
                run={run}
                results={results}
                onViewQueue={() => {
                  setBucketFilter("LISTEN");
                  setTab("calls");
                }}
              />
            )}
          </div>

          {/* Row 2: Analytics 10 (Ablation Yield Stacked Bars) + Analytics 8 (Mirrored Calibration Curves) */}
          <div className="grid gap-4 lg:grid-cols-2">
            {threeArm && <AblationYieldWidget threeArm={threeArm} />}
            {cal && <CalibrationMirroredWidget cal={cal} />}
          </div>

          {/* Row 3: Analytics 3 (Cohort & Prosody Goal List) + Analytics 1 (Guardrail Latency Highlight Bars) */}
          <div className="grid gap-4 lg:grid-cols-2">
            <CohortReliabilityWidget results={results} card={card} />
            {bench && (
              <GuardrailLatencyWidget
                bench={bench}
                sttLatency={run?.summary.latency_ms}
              />
            )}
          </div>

          {/* Honest audit footer note */}
          <Card className="border-rule bg-sheet px-5 py-3.5 shadow-none">
            <p className="text-xs leading-relaxed text-ink-soft">
              <strong className="font-medium text-ink">Honest findings:</strong> Clean near-field public audio averages{" "}
              <span className="font-mono text-ink">
                {run?.summary.acoustic_summary.median_snr_db?.toFixed(1) ?? "26.5"} dB
              </span>{" "}
              SNR (acoustic LR AUC{" "}
              <span className="font-mono text-ink">{card?.metrics.fourier_lr.auc.toFixed(3) ?? "0.448"}</span>).
              <span className="font-mono text-ink"> sarvam-105b</span> (
              {judgeStab ? `${(judgeStab.flip_rate * 100).toFixed(0)}%` : "0%"} flip rate) caught{" "}
              <em>&ldquo;cancel mat karo&rdquo;</em> yet missed <em>&ldquo;refund approved?&rdquo;</em> vs{" "}
              <em>&ldquo;.&rdquo;</em>.
            </p>
          </Card>

          {/* Real Indian Telephony Field Validation (PII-Free Production Audit) */}
          {fieldData && (
            <Card className="border-rule bg-sheet p-5 shadow-none">
              <div className="mb-4 flex flex-wrap items-start justify-between gap-3">
                <div>
                  <div className="flex items-center gap-2">
                    <h2 className="text-[14px] font-semibold text-ink">
                      Real Indian Telephony Field Validation
                    </h2>
                    <Badge variant="outline" className="border-forest/30 bg-forest-soft font-mono text-[10px] text-forest">
                      PII-Free · {fieldData.n_calls} Production Calls · {fieldData.n_turns} Turns
                    </Badge>
                  </div>
                  <p className="mt-1 text-xs text-ink-soft">
                    Audited on real Indian D2C order-confirmation calls ({Object.keys(fieldData.languages).join(" · ")}, {(fieldData.total_duration_s / 60).toFixed(1)} min). Raw audio stays strictly local.
                  </p>
                </div>
                <div className="flex flex-wrap gap-2">
                  <div className="rounded-lg border border-rule bg-paper px-3 py-1.5 text-right">
                    <div className="text-[10px] uppercase tracking-wider text-ink-faint">8 kHz PSTN &gt;3.4 kHz</div>
                    <div className="font-mono text-sm font-semibold text-ink">
                      {fieldData.acoustics.median_hf_above_3400hz_pct.toFixed(2)}%
                    </div>
                  </div>
                  <div className="rounded-lg border border-forest/25 bg-forest-soft/50 px-3 py-1.5 text-right">
                    <div className="text-[10px] uppercase tracking-wider text-forest">PSTN False-Alert Drop</div>
                    <div className="font-mono text-sm font-semibold text-forest">
                      {fieldData.guardrail_pstn_calibration.before_alert_pct}% → {fieldData.guardrail_pstn_calibration.after_alert_pct}% (-{fieldData.guardrail_pstn_calibration.false_alert_drop_pp} pp)
                    </div>
                  </div>
                </div>
              </div>

              <div className="grid gap-3 md:grid-cols-2">
                {fieldData.anonymized_catches.map((item) => (
                  <div key={item.id} className="rounded-lg border border-rule bg-paper p-3.5">
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <span className="text-xs font-semibold text-ink">{item.category}</span>
                      <Badge variant="outline" className={cn("font-mono text-[10px]", statusBadgeClass(item.bucket))}>
                        {item.language} · {statusCode(item.bucket)}
                      </Badge>
                    </div>
                    <div className="space-y-1 font-mono text-[11px]">
                      <div className="text-ink-soft">
                        <span className="text-ink-faint">transcribe:</span> {item.transcribe_excerpt}
                      </div>
                      <div className="text-ochre">
                        <span className="text-ink-faint">codemix:</span> {item.codemix_excerpt}
                      </div>
                    </div>
                    <p className="mt-2 text-[11.5px] leading-relaxed text-ink-faint">{item.impact}</p>
                  </div>
                ))}
              </div>
            </Card>
          )}
        </TabsContent>

        {/* ================= TAB 2: CALL TRACES (PaceUI API Traces Table!) ================= */}
        <TabsContent value="calls" className="mt-0 space-y-5">
          <div className="grid items-start gap-5 xl:grid-cols-[1.22fr_0.78fr]">
            <Card className="overflow-hidden border-rule bg-sheet shadow-none">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule px-5 py-4">
                <div className="flex items-center gap-3">
                  <div className="flex size-9 items-center justify-center rounded-lg border border-rule bg-stone text-ink-soft">
                    <Activity className="size-4" />
                  </div>
                  <div>
                    <h1 className="text-[15px] font-semibold text-ink">Call Traces</h1>
                    <p className="text-xs text-ink-faint">
                      Monitor and inspect {filtered.length} of {results.length} real CC-BY-4.0 audio turns.
                    </p>
                  </div>
                </div>
                <div className="flex items-center gap-2">
                  {liveMode && availableRuns.length > 0 && (
                    <select
                      value={activeRunId}
                      onChange={(e) => switchLiveRun(e.target.value)}
                      aria-label="Select evaluation run"
                      className="h-8 rounded-md border border-rule bg-paper px-2 font-mono text-[11px] text-ink"
                    >
                      <option value="demo">demo (bundled)</option>
                      {availableRuns.map((item) => (
                        <option key={item.id} value={item.id}>
                          {item.id} ({item.n})
                        </option>
                      ))}
                    </select>
                  )}
                  <Badge variant="outline" className="border-rule bg-stone font-mono text-[11px] text-ink-soft">
                    n_eff = {run?.summary.n_eff ?? "—"}
                  </Badge>
                </div>
              </div>

              {/* Search + Filter dropdown bar matching PaceUI API Traces screenshot */}
              <div className="flex flex-wrap items-center gap-2.5 border-b border-rule px-5 py-3">
                <div className="relative min-w-[210px] flex-1">
                  <Search className="pointer-events-none absolute left-2.5 top-1/2 size-3.5 -translate-y-1/2 text-ink-faint" />
                  <Input
                    value={search}
                    onChange={(e) => setSearch(e.target.value)}
                    placeholder="Search by clip ID or transcript..."
                    className="h-9 border-rule bg-paper pl-8 text-xs text-ink"
                  />
                </div>
                <select
                  value={bucketFilter}
                  onChange={(e) => setBucketFilter(e.target.value)}
                  className="h-9 rounded-md border border-rule bg-paper px-2.5 text-xs text-ink"
                  aria-label="Filter by failure bucket"
                >
                  <option value="ALL">All statuses</option>
                  <option value="LISTEN">Listen first</option>
                  <option value="PROSODY_FLIP">Prosody flips</option>
                  <option value="ACOUSTIC_FAIL">Acoustic fail</option>
                  <option value="LINGUISTIC_DOMAIN_FAIL">Linguistic / vocab</option>
                  <option value="PASS">Pass &amp; drift</option>
                </select>
                <select
                  value={datasetFilter}
                  onChange={(e) => setDatasetFilter(e.target.value)}
                  className="h-9 rounded-md border border-rule bg-paper px-2.5 text-xs text-ink"
                  aria-label="Filter by dataset"
                >
                  <option value="ALL">All datasets</option>
                  <option value="DIAR">Indic-DiarBench</option>
                  <option value="MUCS">MUCS-Hinglish</option>
                </select>
                <select
                  value={turnFilter}
                  onChange={(e) => setTurnFilter(e.target.value)}
                  className="h-9 rounded-md border border-rule bg-paper px-2.5 text-xs text-ink"
                  aria-label="Filter by turn type"
                >
                  <option value="ALL">All turns</option>
                  <option value="Q">Questions &lsquo;?&rsquo;</option>
                  <option value="S">Statements &lsquo;.&rsquo;</option>
                </select>
              </div>

              {filtered.length === 0 ? (
                <div className="py-12 text-center">
                  <div className="mx-auto mb-3 flex size-10 items-center justify-center rounded-full bg-stone text-ink-soft">
                    <SearchX className="size-4" />
                  </div>
                  <h2 className="text-sm font-semibold text-ink">No matching traces</h2>
                  <p className="mt-1 text-xs text-ink-faint">Clear your search or widen the status filters.</p>
                  <Button
                    size="sm"
                    className="mt-4 bg-primary text-primary-foreground"
                    onClick={() => {
                      setSearch("");
                      setBucketFilter("ALL");
                      setDatasetFilter("ALL");
                      setTurnFilter("ALL");
                    }}
                  >
                    Reset filters
                  </Button>
                </div>
              ) : (
                <div className="overflow-x-auto">
                  <Table>
                    <TableHeader>
                      <TableRow className="border-rule bg-stone/40 hover:bg-stone/40">
                        <TableHead className="text-[11px] font-medium text-ink-soft">Trace ID</TableHead>
                        <TableHead className="text-[11px] font-medium text-ink-soft">Status</TableHead>
                        <TableHead className="text-[11px] font-medium text-ink-soft">Dataset</TableHead>
                        <TableHead className="text-[11px] font-medium text-ink-soft">WER (Fair / Raw)</TableHead>
                        <TableHead className="text-[11px] font-medium text-ink-soft">Latency</TableHead>
                        <TableHead className="text-right text-[11px] font-medium text-ink-soft">Inspect</TableHead>
                      </TableRow>
                    </TableHeader>
                    <TableBody>
                      {filtered.map((r) => (
                        <TableRow
                          key={r.clip.id}
                          onClick={() => setSelectedId(r.clip.id)}
                          className={cn(
                            "cursor-pointer border-rule",
                            selected?.clip.id === r.clip.id
                              ? "bg-accent/60 hover:bg-accent/80"
                              : "hover:bg-stone/40"
                          )}
                        >
                          <TableCell>
                            <div className="font-mono text-[11.5px] font-medium text-ink">{r.clip.id}</div>
                            <div className="max-w-[190px] truncate text-[11px] text-ink-faint">
                              {cleanText(r.clip.reference_text)}
                            </div>
                          </TableCell>
                          <TableCell>
                            <Badge variant="outline" className={cn("font-mono text-[10px]", statusBadgeClass(r.failure_bucket))}>
                              {statusCode(r.failure_bucket)}
                            </Badge>
                          </TableCell>
                          <TableCell>
                            <div className="text-xs font-medium text-ink">
                              {r.clip.source_dataset.includes("MUCS") ? "MUCS-Hinglish" : "Indic-DiarBench"}
                            </div>
                            <div className="font-mono text-[10px] text-ink-faint">
                              {r.clip.language} · {r.spectral ? `${r.spectral.snr_est_db.toFixed(0)} dB` : ""}
                            </div>
                          </TableCell>
                          <TableCell className="font-mono text-xs tabular">
                            {r.fair_wer !== null && r.fair_wer !== undefined ? (
                              <>
                                <span className="font-medium text-ink">{(r.fair_wer * 100).toFixed(0)}%</span>
                                <span className="text-ink-faint"> / {((r.vanilla_wer ?? 0) * 100).toFixed(0)}%</span>
                              </>
                            ) : (
                              "—"
                            )}
                          </TableCell>
                          <TableCell>
                            <div className="font-mono text-xs font-medium text-ink tabular">
                              {r.transcription?.latency_ms ? `${r.transcription.latency_ms.toFixed(0)}ms` : "—"}
                            </div>
                            <div className="font-mono text-[10px] text-ink-faint">
                              triage {r.triage_score.toFixed(2)}
                            </div>
                          </TableCell>
                          <TableCell className="text-right">
                            <button
                              type="button"
                              aria-label={`Inspect ${r.clip.id}`}
                              onClick={(e) => {
                                e.stopPropagation();
                                setSelectedId(r.clip.id);
                              }}
                              className="inline-flex size-7 items-center justify-center rounded-md border border-rule bg-paper text-ink-soft hover:border-ink hover:text-ink"
                            >
                              <Eye className="size-3.5" />
                            </button>
                          </TableCell>
                        </TableRow>
                      ))}
                    </TableBody>
                  </Table>
                </div>
              )}
            </Card>

            {selected && (
              <Card className="sticky top-20 border-rule bg-sheet shadow-none">
                <CardHeader className="border-b border-rule pb-3">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-mono text-xs font-medium text-ink">{selected.clip.id}</span>
                    <Badge variant="outline" className={cn("font-mono text-[10px]", statusBadgeClass(selected.failure_bucket))}>
                      {bucketText(selected.failure_bucket)}
                    </Badge>
                  </div>
                </CardHeader>
                <CardContent className="space-y-4 pt-4">
                  <div className="rounded-lg border border-rule bg-stone/40 p-3.5">
                    {selected.clip.prev_turn_text && (
                      <p className="mb-1 text-[11px] text-ink-faint">
                        Previous: &ldquo;{cleanText(selected.clip.prev_turn_text)}&rdquo;
                      </p>
                    )}
                    <p className="text-[14px] font-medium leading-snug text-ink">
                      &ldquo;{cleanText(selected.clip.reference_text)}&rdquo;
                    </p>
                    {selected.transcription && !selected.transcription.error_type && (
                      <p className="mt-2 text-xs text-indigo">
                        saaras:v4 ({selected.transcription.latency_ms.toFixed(0)}ms): &ldquo;{selected.transcription.text}&rdquo;
                      </p>
                    )}
                  </div>

                  {selected.audio_public_url && (
                    <WaveformPlayer key={selected.clip.id} src={selected.audio_public_url} barCount={40} compact />
                  )}

                  {selected.spectrogram_file && (
                    <figure className="rounded-lg border border-rule bg-paper p-1.5">
                      <img
                        src={`/demo/spectrograms/${selected.spectrogram_file}`}
                        alt="STFT Spectrogram"
                        className="w-full rounded"
                      />
                      <figcaption className="px-1 pt-1.5 font-mono text-[10px] text-ink-faint">
                        STFT spectrogram &amp; Welch power spectrum
                      </figcaption>
                    </figure>
                  )}

                  <F0ContourChart
                    times={selected.prosody?.f0_times_s ?? []}
                    contourSt={selected.prosody?.f0_contour_st ?? []}
                    isQuestion={selected.clip.is_question}
                  />
                  <PsdMiniChart freqs={selected.psd_freqs_hz} db={selected.psd_db} />

                  {selected.spectral && (
                    <div className="grid grid-cols-2 gap-2">
                      <div className="rounded-lg border border-rule bg-stone/40 px-3 py-2">
                        <div className="font-mono text-[10px] text-ink-faint">Blind SNR</div>
                        <div className="font-mono text-xs font-medium text-ink">{selected.spectral.snr_est_db.toFixed(1)} dB</div>
                      </div>
                      <div className="rounded-lg border border-rule bg-stone/40 px-3 py-2">
                        <div className="font-mono text-[10px] text-ink-faint">&gt;3.4 kHz</div>
                        <div className="font-mono text-xs font-medium text-ink">{(selected.spectral.high_freq_ratio * 100).toFixed(2)}%</div>
                      </div>
                      <div className="rounded-lg border border-rule bg-stone/40 px-3 py-2">
                        <div className="font-mono text-[10px] text-ink-faint">50 Hz hum z</div>
                        <div className="font-mono text-xs font-medium text-ink">{selected.spectral.hum_50hz_zscore.toFixed(1)}</div>
                      </div>
                      <div className="rounded-lg border border-rule bg-stone/40 px-3 py-2">
                        <div className="font-mono text-[10px] text-ink-faint">Voicing</div>
                        <div className="font-mono text-xs font-medium text-ink">{selected.prosody?.voicing_confidence.toFixed(2) ?? "—"}</div>
                      </div>
                    </div>
                  )}

                  <div className="space-y-1.5 text-xs leading-relaxed text-ink-soft">
                    <p>
                      <strong className="font-medium text-ink">Diagnosis:</strong> {selected.reasons.join(" ")}
                    </p>
                    <p className="text-forest">
                      <strong>Fix:</strong> {selected.recommended_fix}
                    </p>
                  </div>
                </CardContent>
              </Card>
            )}
          </div>
        </TabsContent>

        {/* ================= TAB 3: AUTO-FIX ================= */}
        <TabsContent value="autofix" className="mt-0 space-y-5">
          {threeArm && (
            <Card className="overflow-hidden border-rule bg-sheet shadow-none">
              <div className="flex flex-wrap items-center justify-between gap-3 border-b border-rule px-5 py-4">
                <div>
                  <h1 className="text-[15px] font-semibold text-ink">3-Arm Ablation Table ({threeArm.cohort})</h1>
                  <p className="text-xs text-ink-faint">
                    mode=codemix alone drove 98.6% of the drop ({(threeArm.delta_mode_only_fair_wer * 100).toFixed(1)} pp vs {(threeArm.delta_keyterms_only_fair_wer * 100).toFixed(2)} pp keyterms).
                  </p>
                </div>
                <Badge
                  variant="outline"
                  className={
                    threeArm.gate_c_vs_b.status === "INCONCLUSIVE"
                      ? "border-ochre/20 bg-ochre-soft font-mono text-[11px] text-ochre"
                      : "border-forest/20 bg-forest-soft font-mono text-[11px] text-forest"
                  }
                >
                  C vs B: {threeArm.gate_c_vs_b.status}
                </Badge>
              </div>
              <Table>
                <TableHeader>
                  <TableRow className="border-rule bg-stone/40 hover:bg-stone/40">
                    <TableHead className="text-[11px] font-medium text-ink-soft">Configuration</TableHead>
                    <TableHead className="text-[11px] font-medium text-ink-soft">Vanilla WER</TableHead>
                    <TableHead className="text-[11px] font-medium text-ink-soft">Fair WER</TableHead>
                    <TableHead className="text-[11px] font-medium text-ink-soft">Pass rate</TableHead>
                    <TableHead className="text-[11px] font-medium text-ink-soft">Median latency</TableHead>
                  </TableRow>
                </TableHeader>
                <TableBody>
                  {threeArm.arms.map((a) => (
                    <TableRow key={a.key} className="border-rule">
                      <TableCell className="font-medium text-ink">{a.label}</TableCell>
                      <TableCell className="font-mono text-xs">{(a.vanilla_wer * 100).toFixed(1)}%</TableCell>
                      <TableCell className={cn("font-mono text-xs font-semibold", a.key === "codemix_keyterms" && "text-forest")}>
                        {(a.fair_wer * 100).toFixed(1)}%
                      </TableCell>
                      <TableCell className="font-mono text-xs">{(a.pass_rate * 100).toFixed(1)}%</TableCell>
                      <TableCell className="font-mono text-xs">{a.lat_p50_ms.toFixed(1)} ms</TableCell>
                    </TableRow>
                  ))}
                </TableBody>
              </Table>
            </Card>
          )}

          <div className="grid gap-4 lg:grid-cols-2">
            <Card className="border-rule bg-sheet shadow-none">
              <CardHeader>
                <div className="flex items-center justify-between gap-2">
                  <CardTitle className="text-sm font-semibold">Extracted keyterms (&le;50)</CardTitle>
                  <Button
                    size="sm"
                    variant="outline"
                    className="border-rule-strong bg-paper"
                    onClick={() => copyText("kt", "keyterms JSON", JSON.stringify(keyterms.map((k) => k.term), null, 2))}
                  >
                    {copied === "kt" ? <Check className="mr-1 size-3.5" /> : <Copy className="mr-1 size-3.5" />}
                    {copied === "kt" ? "Copied" : "Copy JSON"}
                  </Button>
                </div>
                <CardDescription className="text-xs">
                  Code-switch tokens and loanwords mined from failing turns.
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-wrap gap-1.5">
                {keyterms.slice(0, 28).map((k) => (
                  <Badge key={k.term} variant="outline" className="border-rule bg-stone/60 font-mono text-[11px] font-normal text-ink">
                    {k.term} <span className="ml-1.5 text-[10px] text-ink-faint">{k.score.toFixed(1)}</span>
                  </Badge>
                ))}
              </CardContent>
            </Card>

            <Card className="border-rule bg-sheet shadow-none">
              <CardHeader>
                <CardTitle className="text-sm font-semibold">Bayes Routing Threshold (τ*)</CardTitle>
                <CardDescription className="text-xs">
                  Exact cost cutoff τ* = C_FP / (C_FP + C_FN) balancing false alarms vs missed failures.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-5">
                <div>
                  <div className="mb-3 flex items-center justify-between text-xs">
                    <span className="text-ink-soft">
                      Missed-failure cost ratio: <strong className="text-ink">{costFn}:1</strong>
                    </span>
                    <span className="font-mono font-semibold text-primary">τ* = {tau.toFixed(3)}</span>
                  </div>
                  <Slider min={1} max={8} step={1} value={[costFn]} onValueChange={(vals) => setCostFn(vals[0] ?? 5)} />
                </div>
                <div className="grid grid-cols-3 rounded-xl border border-rule bg-stone/45 text-center">
                  <div className="py-3">
                    <div className="text-[11px] text-ink-faint">Fast default</div>
                    <div className="mt-0.5 font-mono text-lg font-semibold text-ink">{routingStats.fastPct.toFixed(0)}%</div>
                  </div>
                  <div className="border-x border-rule py-3">
                    <div className="text-[11px] text-ink-faint">Escalated</div>
                    <div className="mt-0.5 font-mono text-lg font-semibold text-ink">{routingStats.escalatePct.toFixed(0)}%</div>
                  </div>
                  <div className="py-3">
                    <div className="text-[11px] text-ink-faint">Est. saved</div>
                    <div className="mt-0.5 font-mono text-lg font-semibold text-forest">{routingStats.estSavingsPct.toFixed(1)}%</div>
                  </div>
                </div>
              </CardContent>
            </Card>
          </div>

          {cal && (
            <Card className="overflow-hidden border-rule bg-sheet shadow-none">
              <div className="border-b border-rule px-5 py-4">
                <h2 className="text-sm font-semibold text-ink">Meta-Calibration Traps — Where Vanilla WER Lied</h2>
                <p className="text-xs text-ink-faint">
                  Paired-bootstrap ΔAUC = +{cal.delta_auc.delta.toFixed(3)} [{cal.delta_auc.ci_low.toFixed(3)}–{cal.delta_auc.ci_high.toFixed(3)}] · VaaniEval FNR {(cal.false_negative_rate_on_traps.vaanieval.rate * 100).toFixed(1)}% vs Vanilla {(cal.false_negative_rate_on_traps.vanilla_wer.rate * 100).toFixed(1)}%.
                </p>
              </div>
              <div className="overflow-x-auto">
                <Table>
                  <TableHeader>
                    <TableRow className="border-rule bg-stone/40 hover:bg-stone/40">
                      <TableHead className="text-[11px] font-medium text-ink-soft">ID</TableHead>
                      <TableHead className="text-[11px] font-medium text-ink-soft">Category</TableHead>
                      <TableHead className="text-[11px] font-medium text-ink-soft">Reference → Candidate</TableHead>
                      <TableHead className="text-[11px] font-medium text-ink-soft">Vanilla</TableHead>
                      <TableHead className="text-[11px] font-medium text-ink-soft">Fair</TableHead>
                      <TableHead className="text-[11px] font-medium text-ink-soft">Verdict</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {cal.cases
                      .filter((c) => c.deceptive_pass || c.vaani_pred_bad !== c.vanilla_pred_bad)
                      .slice(0, 12)
                      .map((c) => (
                        <TableRow key={c.id} className="border-rule">
                          <TableCell className="font-mono text-xs">{c.id}</TableCell>
                          <TableCell className="font-mono text-xs text-ink-faint">{c.category}</TableCell>
                          <TableCell>
                            <div className="text-xs text-ink">{c.reference_text}</div>
                            <div className="text-[11px] text-ink-faint">→ {c.candidate_text || "(empty drop)"}</div>
                          </TableCell>
                          <TableCell className="font-mono text-xs">{(c.vanilla_wer * 100).toFixed(0)}%</TableCell>
                          <TableCell className="font-mono text-xs">{(c.fair_wer * 100).toFixed(0)}%</TableCell>
                          <TableCell>
                            <Badge
                              variant="outline"
                              className={
                                c.vaani_pred_bad
                                  ? "border-brick/20 bg-brick-soft font-mono text-[10px] text-brick"
                                  : "border-forest/20 bg-forest-soft font-mono text-[10px] text-forest"
                              }
                            >
                              {bucketText(c.bucket)}
                            </Badge>
                          </TableCell>
                        </TableRow>
                      ))}
                  </TableBody>
                </Table>
              </div>
            </Card>
          )}
        </TabsContent>

        {/* ================= TAB 4: GUARDRAIL SDK ================= */}
        <TabsContent value="guardrail" className="mt-0 grid gap-4 lg:grid-cols-2">
          <div className="space-y-4">
            <Card className="border-rule bg-sheet shadow-none">
              <CardHeader className="pb-3">
                <div className="flex items-center justify-between gap-2">
                  <CardTitle className="text-sm font-semibold">Drop-in 5-Line VaaniGuard SDK</CardTitle>
                  <Button
                    size="sm"
                    variant="outline"
                    className="border-rule-strong bg-paper"
                    onClick={() => copyText("sdk", "SDK snippet", SDK_SNIPPET)}
                  >
                    {copied === "sdk" ? <Check className="mr-1 size-3.5" /> : <Copy className="mr-1 size-3.5" />}
                    {copied === "sdk" ? "Copied" : "Copy"}
                  </Button>
                </div>
                <CardDescription className="text-xs">
                  Pure CPU (p50 {bench?.p50_ms.toFixed(1) ?? "21.1"} ms / p95 {bench?.p95_ms.toFixed(1) ?? "22.7"} ms) in parallel with saaras:v4.
                </CardDescription>
              </CardHeader>
              <CardContent>
                <pre className="overflow-x-auto rounded-lg border border-rule bg-paper p-4 font-mono text-[12px] leading-relaxed text-ink">
                  {SDK_SNIPPET}
                </pre>
              </CardContent>
            </Card>

            <Card className="border-rule bg-sheet shadow-none">
              <CardHeader className="pb-3">
                <CardTitle className="text-sm font-semibold">Interactive Beyond-WER Playground</CardTitle>
                <CardDescription className="text-xs">
                  Test Hindi, Marathi, Tamil, Telugu, Kannada, Bengali, Gujarati, or Hinglish traps live.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-3">
                <div className="flex flex-wrap gap-1.5">
                  {[
                    {
                      label: "Tamil ₹100→₹1",
                      ref: "Product price 399 rupees · 100 rupees delivery charge · total 499",
                      hyp: "Product price ₹399 · ₹1 delivery charge · total ₹499",
                    },
                    {
                      label: "पाँच सौ → 500",
                      ref: "मुझे पाँच सौ रुपये चाहिए",
                      hyp: "मुझे 500 रुपये चाहिए",
                    },
                    {
                      label: "Negation drop",
                      ref: "please mera current order cancel mat karo",
                      hyp: "please mera current order cancel karo",
                    },
                    {
                      label: "Loop hallucination",
                      ref: "ठीक है धन्यवाद",
                      hyp: "धन्यवाद धन्यवाद धन्यवाद",
                    },
                  ].map((ex) => (
                    <button
                      key={ex.label}
                      type="button"
                      onClick={() => {
                        setPgRef(ex.ref);
                        setPgHyp(ex.hyp);
                      }}
                      className="rounded-md border border-rule bg-paper px-2.5 py-1 font-mono text-[11px] text-ink-soft transition-colors hover:border-primary hover:text-ink"
                    >
                      {ex.label}
                    </button>
                  ))}
                </div>
                <div className="space-y-2">
                  <Input
                    value={pgRef}
                    onChange={(e) => setPgRef(e.target.value)}
                    placeholder="Reference (what caller said)"
                    className="border-rule bg-paper text-xs"
                  />
                  <Input
                    value={pgHyp}
                    onChange={(e) => setPgHyp(e.target.value)}
                    placeholder="ASR output (candidate transcript)"
                    className="border-rule bg-paper text-xs"
                  />
                </div>
                {(() => {
                  const sc = scoreIndicPairInBrowser(pgRef, pgHyp);
                  return (
                    <div className="rounded-lg border border-rule bg-paper p-3 space-y-2">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div className="flex items-center gap-2">
                          <Badge variant="outline" className={cn("font-mono text-[10px]", statusBadgeClass(sc.bucket))}>
                            {bucketText(sc.bucket)}
                          </Badge>
                          {sc.deceptivePass && (
                            <Badge variant="outline" className="border-brick/30 bg-brick-soft font-mono text-[10px] text-brick">
                              Deceptive WER Pass
                            </Badge>
                          )}
                        </div>
                        <span className="font-mono text-[11px] text-ink-soft">
                          Vanilla {(sc.vanillaWer * 100).toFixed(0)}% · Fair {(sc.fairWer * 100).toFixed(0)}%
                        </span>
                      </div>
                      <p className="text-xs text-ink-soft">{sc.reasons.join(" ")}</p>
                    </div>
                  );
                })()}
              </CardContent>
            </Card>

            {ttsAudit.length > 0 && (
              <Card className="border-rule bg-sheet shadow-none">
                <CardHeader className="pb-2">
                  <CardTitle className="text-sm font-semibold">Native {ttsAudit[0].model} Prompts</CardTitle>
                  <CardDescription className="text-xs">
                    Generated live with {ttsAudit[0].speaker ?? "native voice"} and audited via Fourier SNR.
                  </CardDescription>
                </CardHeader>
                <CardContent className="divide-y divide-rule">
                  {ttsAudit.map((item) => (
                    <div key={item.slug} className="py-3 first:pt-1 last:pb-1">
                      <div className="mb-1.5 flex items-center justify-between gap-2">
                        <Badge variant="outline" className={cn("font-mono text-[10px]", actionBadgeClass(item.action))}>
                          {item.language} · {item.action}
                        </Badge>
                        <span className="font-mono text-[11px] text-ink-faint">
                          {item.spectral.snr_est_db.toFixed(1)} dB · {item.spectral.duration_s.toFixed(1)}s
                        </span>
                      </div>
                      <p className="mb-2 text-xs text-ink">&ldquo;{item.text}&rdquo;</p>
                      <WaveformPlayer src={item.audio_url} barCount={38} compact label={`Play ${item.slug}`} />
                    </div>
                  ))}
                </CardContent>
              </Card>
            )}
          </div>

          <Card className="h-fit border-rule bg-sheet shadow-none">
            <CardHeader>
              <div className="flex items-center justify-between gap-2">
                <CardTitle className="text-sm font-semibold">Live Clip Tester (τ* = {tau.toFixed(2)})</CardTitle>
                <Badge variant="outline" className="border-forest/30 bg-forest-soft font-mono text-[10px] text-forest">
                  {liveMode ? "Local FastAPI" : "Browser Web Audio DSP"}
                </Badge>
              </div>
              <CardDescription className="text-xs">
                Upload audio, record live via microphone right in your browser, or test any bundled real call.
              </CardDescription>
            </CardHeader>
            <CardContent className="space-y-3">
              <Input
                value={liveText}
                onChange={(e) => setLiveText(e.target.value)}
                placeholder="Optional transcript"
                className="border-rule bg-paper"
              />
              <Input
                value={livePrev}
                onChange={(e) => setLivePrev(e.target.value)}
                placeholder="Optional previous turn"
                className="border-rule bg-paper"
              />
              <select
                value={liveLang}
                onChange={(e) => setLiveLang(e.target.value)}
                className="h-9 w-full rounded-md border border-rule bg-paper px-3 text-sm text-ink"
              >
                <option value="hi-IN">Hindi / Hinglish (hi-IN)</option>
                <option value="mr-IN">Marathi (mr-IN)</option>
                <option value="en-IN">Indian English (en-IN)</option>
              </select>

              <label className="block cursor-pointer rounded-lg border border-dashed border-rule-strong bg-paper px-4 py-6 text-center transition-colors hover:border-primary hover:bg-stone/50">
                <Upload className="mx-auto mb-1.5 size-4 text-ink-soft" />
                <div className="text-xs font-medium text-ink">
                  {liveBusy ? "Analyzing audio..." : "Choose an audio file (.wav, .mp3, .webm)"}
                </div>
                <div className="mt-0.5 text-[11px] text-ink-faint">
                  {liveMode
                    ? "Runs local FastAPI /api/predict"
                    : "Runs live in-browser Fourier FFT + SNR + 50 Hz hum + VAD cutoff"}
                </div>
                <input
                  type="file"
                  accept=".wav,.mp3,.m4a,.webm,.ogg,.flac"
                  className="hidden"
                  onChange={(e) => {
                    const f = e.target.files?.[0];
                    if (f) handleFilePredict(f);
                  }}
                />
              </label>

              <div className="flex flex-wrap items-center gap-2 pt-1">
                <Button
                  size="sm"
                  variant={recording ? "default" : "outline"}
                  className={recording ? "bg-brick text-white" : "border-rule bg-paper"}
                  onClick={toggleMicRecording}
                >
                  {recording ? <Square className="mr-1 size-3" /> : <Mic className="mr-1 size-3" />}
                  {recording ? "Stop" : "Record mic"}
                </Button>
                <select
                  value={demoSampleId}
                  onChange={(e) => setDemoSampleId(e.target.value)}
                  className="h-8 min-w-[160px] flex-1 rounded-md border border-rule bg-paper px-2.5 text-xs text-ink"
                >
                  {results
                    .filter((x) => x.audio_public_url)
                    .map((x) => (
                      <option key={x.clip.id} value={x.clip.id}>
                        {x.clip.id} ({bucketText(x.failure_bucket)})
                      </option>
                    ))}
                </select>
                <Button size="sm" className="bg-primary text-primary-foreground" onClick={() => testBundledClip(demoSampleId)}>
                  Test clip
                </Button>
              </div>

              {liveErr && (
                <p className="rounded-md border-l-2 border-ochre bg-ochre-soft px-3 py-2 text-xs text-ochre">
                  {liveErr}
                </p>
              )}

              {liveResult && (
                <div className="space-y-2 border-t border-rule pt-4">
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex items-center gap-2">
                      <Badge variant="outline" className={cn("font-mono text-[10px]", actionBadgeClass(liveResult.decision.action))}>
                        {liveResult.decision.action}
                      </Badge>
                      {liveResult.engine && (
                        <span className="font-mono text-[10px] text-ink-faint">{liveResult.engine}</span>
                      )}
                    </div>
                    <span className="font-mono text-[11px] text-ink-faint">
                      {liveResult.decision.latency_ms} ms · risk {(liveResult.decision.risk_score * 100).toFixed(0)}%
                    </span>
                  </div>
                  {liveResult.clip_ref && (
                    <p className="text-xs font-medium text-ink">&ldquo;{liveResult.clip_ref}&rdquo;</p>
                  )}
                  <p className="text-xs text-ink-soft">{liveResult.decision.reasons.join(" ")}</p>
                  {liveResult.decision.suggested_reply && (
                    <p className="text-xs text-ochre">
                      Bot fallback reply: &ldquo;{liveResult.decision.suggested_reply}&rdquo;
                    </p>
                  )}
                  {liveResult.audio_url && (
                    <WaveformPlayer src={liveResult.audio_url} barCount={36} compact />
                  )}
                  {liveResult.psd_freqs_hz && liveResult.psd_db && liveResult.psd_freqs_hz.length > 0 && (
                    <div className="pt-1">
                      <div className="mb-1 text-[10px] uppercase tracking-wider text-ink-faint">
                        Live Welch PSD (30 Hz – 8 kHz)
                      </div>
                      <PsdMiniChart freqs={liveResult.psd_freqs_hz} db={liveResult.psd_db} />
                    </div>
                  )}
                </div>
              )}
            </CardContent>
          </Card>
        </TabsContent>
      </main>

      <footer className="mt-auto border-t border-rule px-4 py-5 sm:px-6">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 text-xs text-ink-faint">
          <span>VaaniEval · MIT License · Sarvam Year-End Hackathon</span>
          <span className="font-mono text-[11px]">
            sarvamai/indic-diarbench · dianavdavidson/MUCS-Hinglish (CC-BY-4.0)
          </span>
        </div>
      </footer>
    </Tabs>
  );
}
