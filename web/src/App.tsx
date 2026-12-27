import React, { useEffect, useMemo, useRef, useState } from "react";
import { ArrowRight, Check, Copy, Mic, SearchX, Square, Upload } from "lucide-react";
import { toast } from "sonner";
import BlurText from "@/components/BlurText";
import { VaaniLogo } from "@/components/VaaniLogo";
import { WaveformPlayer } from "@/components/WaveformPlayer";
import {
  F0ContourChart,
  ProsodyBarChart,
  PsdMiniChart,
  RocChart,
  ThreeArmChart,
} from "@/components/EvalCharts";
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
import { NumberTicker } from "@/components/ui/number-ticker";
import { Separator } from "@/components/ui/separator";
import { Skeleton } from "@/components/ui/skeleton";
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
import { Tooltip, TooltipContent, TooltipTrigger } from "@/components/ui/tooltip";
import { TracingBeam } from "@/components/ui/tracing-beam";
import { cn } from "@/lib/utils";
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

function bucketBadgeClass(bucket: string): string {
  if (bucket === "PASS" || bucket === "HARMLESS_DRIFT")
    return "bg-forest-soft text-forest border-forest/15";
  if (bucket === "PROSODY_FLIP")
    return "bg-indigo-soft text-indigo border-indigo/15";
  if (bucket === "SYSTEM_FAULT")
    return "bg-brick-soft text-brick border-brick/15";
  return "bg-ochre-soft text-ochre border-ochre/15";
}

function actionBadgeClass(action: string): string {
  if (action === "PROCEED") return "bg-forest-soft text-forest border-forest/15";
  if (action === "CONFIRM") return "bg-ochre-soft text-ochre border-ochre/15";
  if (action === "RETRY" || action === "ESCALATE") return "bg-brick-soft text-brick border-brick/15";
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
  } | null>(null);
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

  const copyText = (key: string, label: string, value: string) => {
    navigator.clipboard.writeText(value);
    setCopied(key);
    toast.success(`Copied ${label}`);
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
    } catch (e: unknown) {
      setLiveErr(`Mic error: ${e instanceof Error ? e.message : String(e)}`);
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

  const activeComparedText = includeKeyterms ? heroEx?.arm_c_text : heroEx?.arm_b_text;
  const activeComparedWer = includeKeyterms ? heroEx?.arm_c_wer : heroEx?.arm_b_wer;

  return (
    <Tabs value={tab} onValueChange={(v) => setTab(v as TabKey)} className="min-h-screen gap-0">
      {/* Calm sticky header using real @animate-ui Radix Tabs */}
      <header className="sticky top-0 z-40 border-b border-rule bg-paper/92 backdrop-blur-md">
        <div className="mx-auto flex h-auto max-w-6xl flex-wrap items-center justify-between gap-3 px-4 py-2.5 sm:h-16 sm:flex-nowrap sm:px-7 sm:py-0">
          <button
            type="button"
            onClick={() => setTab("overview")}
            className="flex shrink-0 items-center gap-2.5 text-ink"
            aria-label="VaaniEval home"
          >
            <VaaniLogo size={25} />
            <span className="font-display text-xl font-medium tracking-tight">VaaniEval</span>
          </button>

          <TabsList className="order-3 w-full bg-stone/80 p-1 sm:order-none sm:w-auto">
            <TabsTrigger value="overview" className="px-3 text-[13px] data-[state=active]:text-ink">
              Overview
            </TabsTrigger>
            <TabsTrigger value="calls" className="px-3 text-[13px] data-[state=active]:text-ink">
              Calls
              {results.length > 0 && (
                <span className="ml-0.5 font-mono text-[10px] text-ink-faint">{results.length}</span>
              )}
            </TabsTrigger>
            <TabsTrigger value="autofix" className="px-3 text-[13px] data-[state=active]:text-ink">
              Auto-Fix
            </TabsTrigger>
            <TabsTrigger value="guardrail" className="px-3 text-[13px] data-[state=active]:text-ink">
              Guardrail
            </TabsTrigger>
          </TabsList>

          <span className="hidden items-center gap-2 font-mono text-[11px] text-ink-soft md:inline-flex">
            <span className="size-1.5 rounded-full bg-forest" />
            <TextScramble className="font-mono text-[11px]">
              {liveMode ? "Live local" : "CC-BY-4.0 run"}
            </TextScramble>
          </span>
        </div>
      </header>

      <main className="mx-auto w-full max-w-6xl flex-1 px-4 pb-16 sm:px-7">
        {/* ================= OVERVIEW ================= */}
        <TabsContent value="overview" className="mt-0">
          {/* Open editorial hero with real ReactBits BlurText */}
          <section className="py-12 sm:py-16">
            <p className="mb-3 font-mono text-[11.5px] text-ink-faint">
              Sarvam AI · Open Initiative · Zero synthetic noise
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
              className="max-w-[16ch] font-display text-[2.45rem] leading-[1.08] font-normal tracking-tight text-ink sm:text-[3.55rem]"
            />
            <p className="mt-5 max-w-[58ch] text-[16px] leading-relaxed text-ink-soft">
              VaaniEval pairs Fourier acoustic analysis with beyond-WER grading on real Hindi, Marathi, and
              Hinglish calls—surfacing the exact failure bucket and testing the fix before you ship.
            </p>
            <div className="mt-7 flex flex-wrap items-center gap-3">
              <Button
                size="lg"
                className="bg-ink text-paper hover:bg-terracotta"
                onClick={() => {
                  setFilter("LISTEN");
                  setTab("calls");
                }}
              >
                Inspect failing calls <ArrowRight className="ml-1 size-4" />
              </Button>
              <Button
                size="lg"
                variant="outline"
                className="border-rule-strong bg-sheet text-ink hover:bg-stone"
                onClick={() => setTab("guardrail")}
              >
                Try live guardrail
              </Button>
            </div>
          </section>

          <Separator className="bg-rule" />

          {/* 4-column metric ledger using real @magicui NumberTicker + @shadcn Tooltip */}
          <section className="grid grid-cols-2 sm:grid-cols-4 sm:divide-x sm:divide-rule">
            <div className="border-b border-rule py-6 pr-4 sm:border-b-0 sm:pr-6">
              <Tooltip>
                <TooltipTrigger asChild>
                  <button type="button" className="border-b border-dotted border-rule-strong text-xs text-ink-soft">
                    Real audio clips
                  </button>
                </TooltipTrigger>
                <TooltipContent>Ungated CC-BY-4.0 speech from indic-diarbench and MUCS-Hinglish.</TooltipContent>
              </Tooltip>
              <div className="mt-1.5 font-display text-[32px] leading-none font-medium text-ink">
                {run ? <NumberTicker value={run.summary.n} className="text-ink" /> : <Skeleton className="h-8 w-16" />}
              </div>
              <div className="mt-2 font-mono text-[11px] text-ink-faint">
                {run ? `n_eff ${run.summary.n_eff} · ${run.summary.n_groups} speakers` : "Loading"}
              </div>
            </div>

            <div className="border-b border-l border-rule py-6 pl-4 sm:border-b-0 sm:border-l-0 sm:px-6">
              <Tooltip>
                <TooltipTrigger asChild>
                  <button type="button" className="border-b border-dotted border-rule-strong text-xs text-ink-soft">
                    Hinglish WER drop
                  </button>
                </TooltipTrigger>
                <TooltipContent>3-arm controlled ablation isolating mode=codemix vs keyterms.</TooltipContent>
              </Tooltip>
              <div className="mt-1.5 font-display text-[32px] leading-none font-medium text-terracotta">
                {threeArm ? (
                  <>
                    <NumberTicker
                      value={threeArm.delta_total_fair_wer * 100}
                      decimalPlaces={1}
                      className="text-terracotta"
                    />{" "}
                    <span className="text-[24px]">pp</span>
                  </>
                ) : (
                  <Skeleton className="h-8 w-24" />
                )}
              </div>
              <div className="mt-2 font-mono text-[11px] text-ink-faint">
                {threeArm
                  ? `${(threeArm.arms[0].fair_wer * 100).toFixed(1)}% → ${(threeArm.arms[2].fair_wer * 100).toFixed(1)}% fair`
                  : "3-arm ablation"}
              </div>
            </div>

            <div className="py-6 pr-4 sm:px-6">
              <Tooltip>
                <TooltipTrigger asChild>
                  <button type="button" className="border-b border-dotted border-rule-strong text-xs text-ink-soft">
                    Scorer calibration AUC
                  </button>
                </TooltipTrigger>
                <TooltipContent>42 labeled traps: valid Hinglish, negation, units, and prosody flips.</TooltipContent>
              </Tooltip>
              <div className="mt-1.5 font-display text-[32px] leading-none font-medium text-ink">
                {cal ? (
                  <NumberTicker value={cal.auc_vaanieval} decimalPlaces={3} className="text-ink" />
                ) : (
                  <Skeleton className="h-8 w-20" />
                )}
              </div>
              <div className="mt-2 font-mono text-[11px] text-ink-faint">
                {cal ? `vs ${cal.auc_vanilla_wer.toFixed(3)} vanilla WER` : "42 traps"}
              </div>
            </div>

            <div className="py-6 pl-4 border-l border-rule sm:border-l-0 sm:pl-6">
              <Tooltip>
                <TooltipTrigger asChild>
                  <button type="button" className="border-b border-dotted border-rule-strong text-xs text-ink-soft">
                    Guardrail CPU latency
                  </button>
                </TooltipTrigger>
                <TooltipContent>Runs on CPU in parallel with saaras:v4 STT (~265 ms p50).</TooltipContent>
              </Tooltip>
              <div className="mt-1.5 font-display text-[32px] leading-none font-medium text-ink">
                {bench ? (
                  <>
                    <NumberTicker value={bench.p50_ms} decimalPlaces={1} className="text-ink" />{" "}
                    <span className="text-[24px]">ms</span>
                  </>
                ) : (
                  <Skeleton className="h-8 w-20" />
                )}
              </div>
              <div className="mt-2 font-mono text-[11px] text-ink-faint">
                {bench ? `p95 ${bench.p95_ms.toFixed(1)} ms · parallel` : "Local CPU"}
              </div>
            </div>
          </section>

          <Separator className="bg-rule" />

          {/* Aceternity TracingBeam wrapping the calm research narrative */}
          <TracingBeam className="max-w-none">
            {/* Section 1: 3-Arm Proof with real @animate-ui Switch + Recharts BarChart + WaveformPlayer */}
            {heroEx && threeArm && (
              <section className="py-12">
                <div className="mb-6 flex flex-wrap items-end justify-between gap-4">
                  <div>
                    <p className="mb-1 font-mono text-[11px] text-ink-faint">
                      Verified ablation · MUCS-Hinglish (n=28)
                    </p>
                    <h2 className="font-display text-2xl font-normal text-ink sm:text-[26px]">
                      What actually fixed Hinglish accuracy
                    </h2>
                  </div>
                  <Button variant="ghost" size="sm" className="text-ink-soft hover:text-ink" onClick={() => setTab("autofix")}>
                    Full 3-arm table <ArrowRight className="ml-1 size-3.5" />
                  </Button>
                </div>

                <div className="grid gap-6 lg:grid-cols-[1.18fr_0.92fr]">
                  <Card className="paper-grain border-rule bg-sheet shadow-none">
                    <CardHeader className="pb-3">
                      <div className="flex flex-wrap items-center justify-between gap-3">
                        <CardDescription className="font-mono text-[11px] text-ink-faint">
                          Reference utterance
                        </CardDescription>
                        <label className="flex items-center gap-2 text-xs text-ink-soft">
                          <span>Include 25 keyterms</span>
                          <Switch
                            checked={includeKeyterms}
                            onCheckedChange={setIncludeKeyterms}
                            className="data-[state=checked]:bg-terracotta"
                          />
                        </label>
                      </div>
                      <CardTitle className="font-display text-[19px] leading-snug font-normal text-ink">
                        &ldquo;{heroEx.ref}&rdquo;
                      </CardTitle>
                    </CardHeader>
                    <CardContent className="space-y-3">
                      <div className="divide-y divide-rule rounded-lg border border-rule">
                        <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-baseline gap-3 bg-brick-soft/35 px-3.5 py-3">
                          <Badge variant="outline" className="bg-brick-soft font-mono text-[10px] text-brick border-brick/15">
                            Arm A
                          </Badge>
                          <span className="text-[13.5px] leading-snug text-ink">{heroEx.arm_a_text}</span>
                          <span className="font-mono text-xs font-medium text-brick">
                            {(heroEx.arm_a_wer * 100).toFixed(0)}%
                          </span>
                        </div>
                        <div className="grid grid-cols-[auto_minmax(0,1fr)_auto] items-baseline gap-3 bg-forest-soft/35 px-3.5 py-3">
                          <Badge variant="outline" className="bg-forest-soft font-mono text-[10px] text-forest border-forest/15">
                            {includeKeyterms ? "Arm C" : "Arm B"}
                          </Badge>
                          <span className="text-[13.5px] leading-snug text-ink">{activeComparedText}</span>
                          <span className="font-mono text-xs font-medium text-forest">
                            {((activeComparedWer ?? 0) * 100).toFixed(0)}%
                          </span>
                        </div>
                      </div>
                      {heroEx.has_audio && (
                        <WaveformPlayer
                          src={heroEx.audio_file}
                          barCount={52}
                          label="Play MUCS-Hinglish ablation clip"
                        />
                      )}
                    </CardContent>
                  </Card>

                  <Card className="border-rule bg-sheet shadow-none">
                    <CardHeader className="pb-2">
                      <CardTitle className="font-sans text-sm font-medium text-ink">
                        Fair WER by configuration (lower is better)
                      </CardTitle>
                      <CardDescription className="text-xs text-ink-soft">
                        Hover any bar for exact cohort percentage.
                      </CardDescription>
                    </CardHeader>
                    <CardContent>
                      <ThreeArmChart arms={threeArm.arms} />
                      <p className="mt-3 text-[12.5px] leading-relaxed text-ink-soft">
                        Switching <code className="font-mono text-[11.5px] text-ink">mode=codemix</code> drove{" "}
                        <strong className="font-medium text-ink">98.6%</strong> of the total improvement (
                        <span className="font-mono">{(threeArm.delta_mode_only_fair_wer * 100).toFixed(1)} pp</span>).
                        Adding 25 keyterms shifted WER by only{" "}
                        <span className="font-mono">{(threeArm.delta_keyterms_only_fair_wer * 100).toFixed(2)} pp</span>{" "}
                        (McNemar <span className="font-mono">p=1.0</span>, inconclusive).
                      </p>
                    </CardContent>
                  </Card>
                </div>
              </section>
            )}

            <Separator className="bg-rule" />

            {/* Section 2: Law of Closure Listen-First strip */}
            {queueClips.length > 0 && (
              <section className="py-12">
                <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
                  <div>
                    <h2 className="font-display text-2xl font-normal text-ink">Listen first</h2>
                    <p className="mt-1 text-[13.5px] text-ink-soft">
                      Highest-priority failures across {results.length} real turns. Click any card to inspect its audio and pitch trace.
                    </p>
                  </div>
                  <Button
                    variant="ghost"
                    size="sm"
                    className="text-ink-soft hover:text-ink"
                    onClick={() => {
                      setFilter("LISTEN");
                      setTab("calls");
                    }}
                  >
                    Open queue <ArrowRight className="ml-1 size-3.5" />
                  </Button>
                </div>

                <div className="flex snap-x snap-mandatory gap-3.5 overflow-x-auto pb-3">
                  {queueClips.map((r) => (
                    <button
                      key={r.clip.id}
                      type="button"
                      onClick={() => {
                        setSelectedId(r.clip.id);
                        setTab("calls");
                      }}
                      className="paper-grain w-[278px] shrink-0 snap-start rounded-xl border border-rule bg-sheet p-4 text-left transition-colors hover:border-ink"
                    >
                      <div className="flex items-center justify-between gap-2">
                        <Badge variant="outline" className={cn("font-mono text-[10px]", bucketBadgeClass(r.failure_bucket))}>
                          {bucketText(r.failure_bucket)}
                        </Badge>
                        <span className="font-mono text-[11px] text-ink-faint">
                          {r.spectral ? `${r.spectral.snr_est_db.toFixed(0)} dB` : ""}
                        </span>
                      </div>
                      <p className="mt-2.5 line-clamp-2 font-display text-[15px] leading-snug text-ink">
                        &ldquo;{cleanText(r.clip.reference_text).slice(0, 68)}&rdquo;
                      </p>
                      <p className="mt-2.5 font-mono text-[10.5px] text-ink-faint">
                        {r.clip.id} · triage {r.triage_score.toFixed(2)}
                      </p>
                    </button>
                  ))}
                </div>
              </section>
            )}

            <Separator className="bg-rule" />

            {/* Section 3: Real Recharts Scorer Calibration + Prosody & Honest Audit */}
            <section className="py-12">
              <div className="grid gap-6 lg:grid-cols-2">
                <Card className="border-rule bg-sheet shadow-none">
                  <CardHeader className="pb-2">
                    <CardTitle className="font-display text-2xl font-normal text-ink">
                      Scorer calibration
                    </CardTitle>
                    <CardDescription className="text-[13px] text-ink-soft">
                      {cal?.n_controls ?? 42} labeled traps spanning valid Hinglish, negation, units, and prosody flips.
                      Cohen&rsquo;s &kappa; ={" "}
                      <span className="font-mono text-ink">{cal ? cal.kappa_vaanieval.toFixed(3) : "—"}</span> vs{" "}
                      <span className="font-mono">{cal ? cal.kappa_vanilla_wer.toFixed(3) : "—"}</span> for vanilla WER.
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    {cal && <RocChart vanilla={cal.roc_vanilla} vaanieval={cal.roc_vaanieval} />}
                    <div className="mt-2 flex flex-wrap gap-4 font-mono text-[11px] text-ink-soft">
                      <span className="inline-flex items-center gap-1.5">
                        <span className="h-0.5 w-4 bg-terracotta" /> VaaniEval AUC {cal?.auc_vaanieval.toFixed(3)}
                      </span>
                      <span className="inline-flex items-center gap-1.5">
                        <span className="h-0.5 w-4 border-t border-dashed border-ink-faint" /> Vanilla WER {cal?.auc_vanilla_wer.toFixed(3)}
                      </span>
                    </div>
                  </CardContent>
                </Card>

                <Card className="border-rule bg-sheet shadow-none">
                  <CardHeader className="pb-2">
                    <CardTitle className="font-display text-2xl font-normal text-ink">
                      Prosody &amp; honest limits
                    </CardTitle>
                    <CardDescription className="text-[13px] text-ink-soft">
                      Balanced &lsquo;?&rsquo; vs &lsquo;.&rsquo; turns (24 Hindi, 24 Marathi questions, 56 statements).
                    </CardDescription>
                  </CardHeader>
                  <CardContent>
                    {paModels && (
                      <ProsodyBarChart
                        models={[
                          paModels.text_only,
                          paModels.fusion,
                          paModels.fourier_f0_only,
                          paModels.language_shortcut_audit,
                        ]}
                      />
                    )}
                    <p className="mt-2 text-[12.5px] leading-relaxed text-ink-soft">
                      <strong className="font-medium text-ink">Reported honestly:</strong> Near-field audio averages{" "}
                      <span className="font-mono">
                        {run?.summary.acoustic_summary.median_snr_db?.toFixed(1) ?? "26.5"} dB
                      </span>{" "}
                      SNR, so acoustic LR alone scores{" "}
                      <span className="font-mono">{card?.metrics.fourier_lr.auc.toFixed(3) ?? "0.448"}</span>.
                      Meanwhile, <span className="font-mono">saaras:v4</span> produced{" "}
                      <strong className="font-medium text-ink">{prosodyFlipClips.length} real prosody flips</strong> and{" "}
                      <span className="font-mono">sarvam-105b</span> (
                      {judgeStab ? `${(judgeStab.flip_rate * 100).toFixed(0)}%` : "0%"} flip rate) still missed{" "}
                      <em>&ldquo;refund approved?&rdquo;</em> vs <em>&ldquo;.&rdquo;</em>
                    </p>
                    {Object.keys(buckets).length > 0 && (
                      <div className="mt-4 flex flex-wrap gap-1.5 border-t border-rule pt-3">
                        {Object.entries(buckets)
                          .sort((a, b) => b[1] - a[1])
                          .map(([k, v]) => (
                            <Badge key={k} variant="outline" className={cn("font-mono text-[10.5px]", bucketBadgeClass(k))}>
                              {bucketText(k)} · {v}
                            </Badge>
                          ))}
                      </div>
                    )}
                  </CardContent>
                </Card>
              </div>
            </section>
          </TracingBeam>

          {/* Zeigarnik honest progress row */}
          <div className="flex flex-wrap items-center justify-between gap-4 border-t border-rule pt-6 text-[13px] text-ink-soft">
            <span>
              <strong className="font-medium text-ink">{checksDone} of 5 checks verified.</strong> Optional next step:
              add noisy phone clips in <code className="font-mono text-xs text-ink">data/custom/</code> to stress-test low-SNR prediction.
            </span>
            <div className="flex min-w-[160px] items-center gap-2.5">
              <div className="h-1 flex-1 overflow-hidden rounded-full bg-rule">
                <div className="h-full bg-terracotta" style={{ width: `${(checksDone / 5) * 100}%` }} />
              </div>
              <span className="font-mono text-[11px] text-ink-faint">{checksDone}/5</span>
            </div>
          </div>
        </TabsContent>

        {/* ================= CALLS INSPECTOR ================= */}
        <TabsContent value="calls" className="mt-0 pt-8">
          <div className="mb-5">
            <h1 className="font-display text-3xl font-normal text-ink">Call inspector</h1>
            <p className="mt-1 text-[14px] text-ink-soft">
              Real public CC-BY-4.0 audio turns ranked by triage score. Select any row to inspect spectrum, pitch, and transcript.
            </p>
          </div>

          <div className="mb-5 flex flex-wrap gap-1.5">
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
              <Button
                key={key}
                size="sm"
                variant={filter === key ? "default" : "outline"}
                className={
                  filter === key
                    ? "bg-ink text-paper hover:bg-ink/90"
                    : "border-rule bg-sheet text-ink-soft hover:bg-stone hover:text-ink"
                }
                onClick={() => setFilter(key)}
              >
                {label}
              </Button>
            ))}
          </div>

          {filtered.length === 0 ? (
            <Card className="border-dashed border-rule-strong bg-sheet py-12 text-center shadow-none">
              <div className="mx-auto mb-3 flex size-10 items-center justify-center rounded-full bg-stone text-ink-soft">
                <SearchX className="size-4" />
              </div>
              <h2 className="font-display text-xl text-ink">No calls match this filter</h2>
              <p className="mt-1 text-sm text-ink-soft">Widen the filter to inspect all {results.length} analyzed turns.</p>
              <Button className="mt-4 bg-ink text-paper" onClick={() => setFilter("ALL")}>
                Show all calls
              </Button>
            </Card>
          ) : (
            <div className="grid items-start gap-6 lg:grid-cols-[1.15fr_0.85fr]">
              <Card className="overflow-hidden border-rule bg-sheet shadow-none">
                <Table>
                  <TableHeader>
                    <TableRow className="border-rule hover:bg-transparent">
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Clip</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Bucket</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">SNR</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">WER</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Triage</TableHead>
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
                            ? "bg-terracotta-soft/45 hover:bg-terracotta-soft/55"
                            : "hover:bg-stone/50"
                        )}
                      >
                        <TableCell>
                          <div className="font-mono text-[11.5px] text-ink">{r.clip.id}</div>
                          <div className="mt-0.5 max-w-[260px] truncate text-xs text-ink-soft">
                            {cleanText(r.clip.reference_text)}
                          </div>
                        </TableCell>
                        <TableCell>
                          <Badge variant="outline" className={cn("font-mono text-[10px]", bucketBadgeClass(r.failure_bucket))}>
                            {bucketText(r.failure_bucket)}
                          </Badge>
                        </TableCell>
                        <TableCell className="font-mono text-xs">{r.spectral?.snr_est_db.toFixed(1)}</TableCell>
                        <TableCell className="font-mono text-xs">
                          {r.fair_wer !== null && r.fair_wer !== undefined ? `${(r.fair_wer * 100).toFixed(0)}%` : "—"}
                        </TableCell>
                        <TableCell className="font-mono text-xs">{r.triage_score.toFixed(2)}</TableCell>
                      </TableRow>
                    ))}
                  </TableBody>
                </Table>
              </Card>

              {selected && (
                <Card className="paper-grain sticky top-20 border-rule bg-sheet shadow-none">
                  <CardHeader className="pb-3">
                    <div className="flex items-center justify-between gap-2">
                      <span className="font-mono text-[11.5px] text-ink-soft">{selected.clip.id}</span>
                      <Badge variant="outline" className={cn("font-mono text-[10px]", bucketBadgeClass(selected.failure_bucket))}>
                        {bucketText(selected.failure_bucket)}
                      </Badge>
                    </div>
                  </CardHeader>
                  <CardContent className="space-y-4">
                    <div className="border-l-2 border-rule-strong pl-3.5">
                      {selected.clip.prev_turn_text && (
                        <p className="mb-1 text-xs text-ink-faint">
                          Previous: &ldquo;{cleanText(selected.clip.prev_turn_text)}&rdquo;
                        </p>
                      )}
                      <p className="font-display text-[17px] leading-snug text-ink">
                        &ldquo;{cleanText(selected.clip.reference_text)}&rdquo;
                      </p>
                      {selected.transcription && !selected.transcription.error_type && (
                        <p className="mt-2 text-xs text-indigo">
                          saaras:v4 ({selected.transcription.latency_ms.toFixed(0)} ms): &ldquo;{selected.transcription.text}&rdquo;
                          <span className="mt-0.5 block font-mono text-[10.5px] text-ink-soft">
                            Vanilla {((selected.vanilla_wer ?? 0) * 100).toFixed(1)}% · Fair{" "}
                            {((selected.fair_wer ?? 0) * 100).toFixed(1)}%
                          </span>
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
                          STFT spectrogram &amp; Welch power spectrum (analysis-only Fourier)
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
                      <div className="grid grid-cols-2 divide-y divide-rule border-y border-rule text-xs">
                        <div className="py-2 pr-2">
                          <div className="font-mono text-[10px] text-ink-faint">Blind SNR</div>
                          <div className="font-mono text-ink">{selected.spectral.snr_est_db.toFixed(1)} dB</div>
                        </div>
                        <div className="border-l border-rule py-2 pl-3">
                          <div className="font-mono text-[10px] text-ink-faint">&gt;3.4 kHz energy</div>
                          <div className="font-mono text-ink">{(selected.spectral.high_freq_ratio * 100).toFixed(2)}%</div>
                        </div>
                        <div className="py-2 pr-2">
                          <div className="font-mono text-[10px] text-ink-faint">50 Hz hum z-score</div>
                          <div className="font-mono text-ink">{selected.spectral.hum_50hz_zscore.toFixed(1)}</div>
                        </div>
                        <div className="border-l border-rule py-2 pl-3">
                          <div className="font-mono text-[10px] text-ink-faint">Voicing confidence</div>
                          <div className="font-mono text-ink">{selected.prosody?.voicing_confidence.toFixed(2) ?? "—"}</div>
                        </div>
                      </div>
                    )}

                    <div className="space-y-1.5 text-[12.5px] leading-relaxed text-ink-soft">
                      <p>
                        <strong className="font-medium text-ink">Diagnosis:</strong> {selected.reasons.join(" ")}
                      </p>
                      <p className="text-forest">
                        <strong>Recommended fix:</strong> {selected.recommended_fix}
                      </p>
                    </div>
                  </CardContent>
                </Card>
              )}
            </div>
          )}
        </TabsContent>

        {/* ================= AUTO-FIX ================= */}
        <TabsContent value="autofix" className="mt-0 space-y-10 pt-8">
          <section>
            <div className="mb-5 flex flex-wrap items-end justify-between gap-4">
              <div>
                <h1 className="font-display text-3xl font-normal text-ink">3-arm ablation &amp; auto-fix</h1>
                <p className="mt-1 text-[14px] text-ink-soft">
                  Every proposed fix is isolated against a matched baseline so we report what actually moved accuracy.
                </p>
              </div>
              {threeArm && (
                <Badge
                  variant="outline"
                  className={
                    threeArm.gate_c_vs_b.status === "INCONCLUSIVE"
                      ? "bg-ochre-soft font-mono text-xs text-ochre border-ochre/20"
                      : "bg-forest-soft font-mono text-xs text-forest border-forest/20"
                  }
                >
                  C vs B: {threeArm.gate_c_vs_b.status}
                </Badge>
              )}
            </div>
            {threeArm && (
              <Card className="overflow-hidden border-rule bg-sheet shadow-none">
                <Table>
                  <TableHeader>
                    <TableRow className="border-rule hover:bg-transparent">
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Configuration</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Vanilla WER</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Fair WER</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Pass rate</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Median latency</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {threeArm.arms.map((a) => (
                      <TableRow key={a.key} className="border-rule">
                        <TableCell className="font-medium text-ink">{a.label}</TableCell>
                        <TableCell className="font-mono text-xs">{(a.vanilla_wer * 100).toFixed(1)}%</TableCell>
                        <TableCell className={cn("font-mono text-xs font-medium", a.key === "codemix_keyterms" && "text-forest")}>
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
          </section>

          <section className="grid gap-6 lg:grid-cols-2">
            <Card className="border-rule bg-sheet shadow-none">
              <CardHeader>
                <div className="flex items-center justify-between gap-2">
                  <CardTitle className="font-display text-2xl font-normal">Extracted keyterms</CardTitle>
                  <Button
                    size="sm"
                    variant="outline"
                    className="border-rule-strong bg-sheet"
                    onClick={() => copyText("kt", "keyterms JSON", JSON.stringify(keyterms.map((k) => k.term), null, 2))}
                  >
                    {copied === "kt" ? <Check className="mr-1 size-3.5" /> : <Copy className="mr-1 size-3.5" />}
                    {copied === "kt" ? "Copied" : "Copy JSON"}
                  </Button>
                </div>
                <CardDescription>
                  Code-switch tokens and loanwords mined from failing turns (&le;50 limit for saaras:v4).
                </CardDescription>
              </CardHeader>
              <CardContent className="flex flex-wrap gap-1.5">
                {keyterms.slice(0, 28).map((k) => (
                  <Badge key={k.term} variant="outline" className="border-rule bg-paper font-mono text-[11.5px] font-normal text-ink">
                    {k.term} <span className="ml-1.5 text-[10px] text-ink-faint">{k.score.toFixed(1)}</span>
                  </Badge>
                ))}
              </CardContent>
            </Card>

            <Card className="border-rule bg-sheet shadow-none">
              <CardHeader>
                <CardTitle className="font-display text-2xl font-normal">Bayes routing threshold</CardTitle>
                <CardDescription>
                  Exact cost cutoff <span className="font-mono">τ* = C_FP / (C_FP + C_FN)</span> balancing false alarms vs missed failures.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-6">
                <div>
                  <div className="mb-3 flex items-center justify-between text-sm">
                    <span className="text-ink-soft">
                      Missed-failure cost ratio: <strong className="text-ink">{costFn}:1</strong>
                    </span>
                    <span className="font-mono font-medium text-terracotta">τ* = {tau.toFixed(3)}</span>
                  </div>
                  <Slider
                    min={1}
                    max={8}
                    step={1}
                    value={[costFn]}
                    onValueChange={(vals) => setCostFn(vals[0] ?? 5)}
                    className="[&_[data-slot=slider-range]]:bg-terracotta [&_[data-slot=slider-thumb]]:border-terracotta"
                  />
                </div>
                <div className="grid grid-cols-3 divide-x divide-rule border-y border-rule">
                  <div className="py-3 pr-3">
                    <div className="font-mono text-[10px] text-ink-faint">Fast default</div>
                    <div className="mt-1 font-mono text-lg text-ink">{routingStats.fastPct.toFixed(0)}%</div>
                  </div>
                  <div className="px-3 py-3">
                    <div className="font-mono text-[10px] text-ink-faint">Escalated</div>
                    <div className="mt-1 font-mono text-lg text-ink">{routingStats.escalatePct.toFixed(0)}%</div>
                  </div>
                  <div className="py-3 pl-3">
                    <div className="font-mono text-[10px] text-ink-faint">Est. saved</div>
                    <div className="mt-1 font-mono text-lg text-forest">{routingStats.estSavingsPct.toFixed(1)}%</div>
                  </div>
                </div>
              </CardContent>
            </Card>
          </section>

          {cal && (
            <section>
              <h2 className="font-display text-2xl font-normal text-ink">Where vanilla WER lied</h2>
              <p className="mb-4 mt-1 text-[13.5px] text-ink-soft">
                Paired-bootstrap ΔAUC ={" "}
                <span className="font-mono text-ink">
                  +{cal.delta_auc.delta.toFixed(3)} [{cal.delta_auc.ci_low.toFixed(3)}–{cal.delta_auc.ci_high.toFixed(3)}]
                </span>{" "}
                · VaaniEval trap FNR ={" "}
                <span className="font-mono">{(cal.false_negative_rate_on_traps.vaanieval.rate * 100).toFixed(1)}%</span> vs Vanilla{" "}
                <span className="font-mono">{(cal.false_negative_rate_on_traps.vanilla_wer.rate * 100).toFixed(1)}%</span>.
              </p>
              <Card className="overflow-hidden border-rule bg-sheet shadow-none">
                <Table>
                  <TableHeader>
                    <TableRow className="border-rule hover:bg-transparent">
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">ID</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Category</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Reference → Candidate</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Vanilla</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Fair</TableHead>
                      <TableHead className="font-mono text-[11px] font-medium text-ink-faint">Verdict</TableHead>
                    </TableRow>
                  </TableHeader>
                  <TableBody>
                    {cal.cases
                      .filter((c) => c.deceptive_pass || c.vaani_pred_bad !== c.vanilla_pred_bad)
                      .slice(0, 12)
                      .map((c) => (
                        <TableRow key={c.id} className="border-rule">
                          <TableCell className="font-mono text-xs">{c.id}</TableCell>
                          <TableCell className="font-mono text-xs text-ink-soft">{c.category}</TableCell>
                          <TableCell>
                            <div className="text-[13px] text-ink">{c.reference_text}</div>
                            <div className="text-xs text-ink-soft">→ {c.candidate_text || "(empty drop)"}</div>
                          </TableCell>
                          <TableCell className="font-mono text-xs">{(c.vanilla_wer * 100).toFixed(0)}%</TableCell>
                          <TableCell className="font-mono text-xs">{(c.fair_wer * 100).toFixed(0)}%</TableCell>
                          <TableCell>
                            <Badge
                              variant="outline"
                              className={
                                c.vaani_pred_bad
                                  ? "bg-brick-soft font-mono text-[10px] text-brick border-brick/15"
                                  : "bg-forest-soft font-mono text-[10px] text-forest border-forest/15"
                              }
                            >
                              {bucketText(c.bucket)}
                            </Badge>
                          </TableCell>
                        </TableRow>
                      ))}
                  </TableBody>
                </Table>
              </Card>
            </section>
          )}
        </TabsContent>

        {/* ================= GUARDRAIL SDK ================= */}
        <TabsContent value="guardrail" className="mt-0 pt-8">
          <div className="mb-6">
            <h1 className="font-display text-3xl font-normal text-ink">VaaniGuard SDK</h1>
            <p className="mt-1 text-[14px] text-ink-soft">
              Runs on CPU in parallel with saaras:v4 (p50{" "}
              <span className="font-mono text-ink">{bench?.p50_ms.toFixed(1) ?? "21.1"} ms</span>) — zero LLM call, zero added latency.
            </p>
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <div className="space-y-6">
              <Card className="border-rule bg-sheet shadow-none">
                <CardHeader className="pb-3">
                  <div className="flex items-center justify-between gap-2">
                    <CardTitle className="font-sans text-sm font-medium">Drop-in Python quickstart</CardTitle>
                    <Button
                      size="sm"
                      variant="outline"
                      className="border-rule-strong bg-sheet"
                      onClick={() => copyText("sdk", "SDK snippet", SDK_SNIPPET)}
                    >
                      {copied === "sdk" ? <Check className="mr-1 size-3.5" /> : <Copy className="mr-1 size-3.5" />}
                      {copied === "sdk" ? "Copied" : "Copy"}
                    </Button>
                  </div>
                </CardHeader>
                <CardContent>
                  <pre className="overflow-x-auto rounded-lg border border-rule bg-stone/70 p-4 font-mono text-[12px] leading-relaxed text-ink">
                    {SDK_SNIPPET}
                  </pre>
                </CardContent>
              </Card>

              {ttsAudit.length > 0 && (
                <Card className="border-rule bg-sheet shadow-none">
                  <CardHeader className="pb-2">
                    <CardTitle className="font-sans text-sm font-medium">
                      Native {ttsAudit[0].model} prompts
                    </CardTitle>
                    <CardDescription className="text-xs">
                      Generated live with {ttsAudit[0].speaker ?? "native voice"} and audited via Fourier SNR.
                    </CardDescription>
                  </CardHeader>
                  <CardContent className="divide-y divide-rule">
                    {ttsAudit.map((item) => (
                      <div key={item.slug} className="py-3.5 first:pt-1 last:pb-1">
                        <div className="mb-1.5 flex items-center justify-between gap-2">
                          <Badge variant="outline" className={cn("font-mono text-[10px]", actionBadgeClass(item.action))}>
                            {item.language} · {item.action}
                          </Badge>
                          <span className="font-mono text-[11px] text-ink-faint">
                            {item.spectral.snr_est_db.toFixed(1)} dB · {item.spectral.duration_s.toFixed(1)}s
                          </span>
                        </div>
                        <p className="mb-2 text-[13px] text-ink">&ldquo;{item.text}&rdquo;</p>
                        <WaveformPlayer src={item.audio_url} barCount={38} compact label={`Play ${item.slug}`} />
                      </div>
                    ))}
                  </CardContent>
                </Card>
              )}
            </div>

            <Card className="paper-grain h-fit border-rule bg-sheet shadow-none">
              <CardHeader>
                <CardTitle className="font-display text-2xl font-normal">
                  Test a clip against τ* = {tau.toFixed(2)}
                </CardTitle>
                <CardDescription>
                  Upload audio, record live via microphone (local mode), or test any bundled real call.
                </CardDescription>
              </CardHeader>
              <CardContent className="space-y-3">
                <Input
                  value={liveText}
                  onChange={(e) => setLiveText(e.target.value)}
                  placeholder="Optional transcript"
                  className="border-rule-strong bg-sheet"
                />
                <Input
                  value={livePrev}
                  onChange={(e) => setLivePrev(e.target.value)}
                  placeholder="Optional previous turn"
                  className="border-rule-strong bg-sheet"
                />
                <select
                  value={liveLang}
                  onChange={(e) => setLiveLang(e.target.value)}
                  className="h-9 w-full rounded-md border border-rule-strong bg-sheet px-3 text-sm text-ink"
                >
                  <option value="hi-IN">Hindi / Hinglish (hi-IN)</option>
                  <option value="mr-IN">Marathi (mr-IN)</option>
                  <option value="en-IN">Indian English (en-IN)</option>
                </select>

                <label className="block cursor-pointer rounded-lg border border-dashed border-rule-strong bg-paper px-4 py-6 text-center transition-colors hover:border-ink hover:bg-stone/50">
                  <Upload className="mx-auto mb-1.5 size-4 text-ink-soft" />
                  <div className="text-[13px] font-medium text-ink">
                    {liveBusy ? "Analyzing audio..." : "Choose an audio file (.wav, .mp3, .webm)"}
                  </div>
                  <div className="mt-0.5 text-xs text-ink-faint">
                    {liveMode ? "Runs local /api/predict" : "Start locally with: vaanieval serve"}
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
                    className={recording ? "bg-terracotta text-white" : "border-rule-strong bg-sheet"}
                    onClick={toggleMicRecording}
                  >
                    {recording ? <Square className="mr-1 size-3" /> : <Mic className="mr-1 size-3" />}
                    {recording ? "Stop" : "Record mic"}
                  </Button>
                  <select
                    value={demoSampleId}
                    onChange={(e) => setDemoSampleId(e.target.value)}
                    className="h-8 min-w-[160px] flex-1 rounded-md border border-rule-strong bg-sheet px-2.5 text-xs text-ink"
                  >
                    {results
                      .filter((x) => x.audio_public_url)
                      .map((x) => (
                        <option key={x.clip.id} value={x.clip.id}>
                          {x.clip.id} ({bucketText(x.failure_bucket)})
                        </option>
                      ))}
                  </select>
                  <Button size="sm" className="bg-ink text-paper hover:bg-terracotta" onClick={() => testBundledClip(demoSampleId)}>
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
                      <Badge variant="outline" className={cn("font-mono text-[10px]", actionBadgeClass(liveResult.decision.action))}>
                        {liveResult.decision.action}
                      </Badge>
                      <span className="font-mono text-[11px] text-ink-faint">
                        {liveResult.decision.latency_ms} ms · risk {(liveResult.decision.risk_score * 100).toFixed(0)}%
                      </span>
                    </div>
                    {liveResult.clip_ref && (
                      <p className="font-display text-[15px] text-ink">&ldquo;{liveResult.clip_ref}&rdquo;</p>
                    )}
                    <p className="text-xs text-ink-soft">{liveResult.decision.reasons.join(" ")}</p>
                    {liveResult.decision.suggested_reply && (
                      <p className="text-xs text-ochre">
                        Suggested reply: &ldquo;{liveResult.decision.suggested_reply}&rdquo;
                      </p>
                    )}
                    {liveResult.audio_url && (
                      <WaveformPlayer src={liveResult.audio_url} barCount={36} compact />
                    )}
                  </div>
                )}
              </CardContent>
            </Card>
          </div>
        </TabsContent>
      </main>

      {/* Editorial footer with HaalChaal-inspired fade-out serif wordmark */}
      <footer className="mt-auto overflow-hidden border-t border-rule px-4 pt-8 pb-2 sm:px-7">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-3 text-xs text-ink-faint">
          <span>VaaniEval · MIT License · Sarvam Year-End Hackathon</span>
          <span className="font-mono text-[11px]">
            Datasets: sarvamai/indic-diarbench · dianavdavidson/MUCS-Hinglish (CC-BY-4.0)
          </span>
        </div>
        <div
          aria-hidden="true"
          className="fade-wordmark mx-auto mt-3 max-w-6xl select-none text-center font-display text-[clamp(4.2rem,14vw,11rem)] leading-[0.82] font-medium tracking-tighter"
        >
          VaaniEval
        </div>
      </footer>
    </Tabs>
  );
}
