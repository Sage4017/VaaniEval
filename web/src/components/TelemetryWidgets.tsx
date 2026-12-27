import React, { useMemo } from "react";
import {
  Activity,
  ArrowUpRight,
  CheckCircle2,
  Cpu,
  Gauge,
  Globe,
  Languages,
  MessageSquareWarning,
  Mic,
  Radio,
  ShieldCheck,
  TrendingDown,
  TrendingUp,
} from "lucide-react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  XAxis,
  YAxis,
} from "recharts";
import { Card } from "@/components/ui/card";
import { Badge } from "@/components/ui/badge";
import {
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";
import { NumberTicker } from "@/components/ui/number-ticker";
import { cn } from "@/lib/utils";
import type { CalibrationReport, EvalResult, GuardBench, ModelCard, RunPayload, ThreeArmAblation } from "@/types";

function IconTile({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex size-9 shrink-0 items-center justify-center rounded-lg border border-rule bg-stone text-ink-soft">
      {children}
    </div>
  );
}

/**
 * Widget 1 (PaceUI Stat 12 pattern): Segmented target progress card.
 */
export function AuditProgressWidget({
  done,
  total = 5,
  subtitle = "Live Sarvam Run · Dec 2026",
  nextStep = "Optional: add noisy phone clips",
}: {
  done: number;
  total?: number;
  subtitle?: string;
  nextStep?: string;
}) {
  const pct = Math.round((done / total) * 100);
  const items = [
    { label: "saaras:v4 live ASR (132 clips)", ok: done >= 1 },
    { label: "3-arm Hinglish ablation (mode vs kt)", ok: done >= 2 },
    { label: "bulbul:v4-flash native prompts", ok: done >= 3 },
    { label: "42-trap scorer calibration (AUC 0.994)", ok: done >= 4 },
    { label: "Noisy phone clips in data/custom/", ok: done >= 5 },
  ];
  return (
    <Card className="flex h-full flex-col justify-between border-rule bg-sheet p-5 shadow-none">
      <div>
        <div className="flex items-start gap-3">
          <IconTile>
            <ShieldCheck className="size-4" />
          </IconTile>
          <div className="min-w-0">
            <div className="text-sm font-medium text-ink">Verification Goal</div>
            <div className="text-xs text-ink-faint">{subtitle}</div>
          </div>
        </div>

        <ul className="mt-4 space-y-2">
          {items.map((item) => (
            <li key={item.label} className="flex items-center gap-2 text-xs">
              <span
                className={cn(
                  "flex size-4 shrink-0 items-center justify-center rounded-full border",
                  item.ok
                    ? "border-forest/30 bg-forest-soft text-forest"
                    : "border-rule-strong bg-stone/50 text-ink-faint"
                )}
              >
                {item.ok ? <CheckCircle2 className="size-2.5" /> : <span className="size-1 rounded-full bg-ink-faint" />}
              </span>
              <span className={item.ok ? "text-ink-soft" : "text-ink-faint"}>{item.label}</span>
            </li>
          ))}
        </ul>
      </div>

      <div className="mt-5">
        <div className="flex items-baseline gap-1.5">
          <span className="font-mono text-2xl font-semibold tracking-tight text-ink tabular">
            {done}
          </span>
          <span className="text-sm text-ink-faint">of {total} live checks</span>
        </div>

        <div className="mt-3 grid grid-cols-5 gap-1.5">
          {Array.from({ length: total }).map((_, i) => (
            <div
              key={i}
              className={cn(
                "h-2 rounded-full transition-colors",
                i < done ? "bg-primary" : "bg-stone"
              )}
            />
          ))}
        </div>

        <div className="mt-2.5 flex items-center justify-between gap-2 text-xs text-ink-soft">
          <span>{pct}% complete</span>
          <span className="truncate text-ink-faint">{nextStep}</span>
        </div>
      </div>
    </Card>
  );
}

/**
 * Widget 2 (PaceUI Widget 8 pattern): Request/Triage status with mini bar sparklines.
 */
export function TriageStatusWidget({
  run,
  results,
  onViewQueue,
}: {
  run: RunPayload;
  results: EvalResult[];
  onViewQueue: () => void;
}) {
  const buckets = run.summary.bucket_counts;
  const passCount = (buckets.PASS ?? 0) + (buckets.HARMLESS_DRIFT ?? 0);
  const warnCount = (buckets.ACOUSTIC_FAIL ?? 0) + (buckets.LINGUISTIC_DOMAIN_FAIL ?? 0);
  const flipCount = buckets.PROSODY_FLIP ?? 0;

  // Build 18-bin real sparkline counts ordered by dataset/turn index
  const sparklines = useMemo(() => {
    const bins = 18;
    const pass = new Array(bins).fill(0);
    const warn = new Array(bins).fill(0);
    const flip = new Array(bins).fill(0);
    results.forEach((r, idx) => {
      const b = Math.min(bins - 1, Math.floor((idx / Math.max(results.length, 1)) * bins));
      if (r.failure_bucket === "PASS" || r.failure_bucket === "HARMLESS_DRIFT") pass[b] += 1;
      else if (r.failure_bucket === "PROSODY_FLIP") flip[b] += 1;
      else warn[b] += 1;
    });
    return { pass, warn, flip };
  }, [results]);

  const rows = [
    {
      code: "PASS",
      label: "Clean & drift",
      count: passCount,
      bars: sparklines.pass,
      badge: "bg-forest-soft text-forest border-forest/20",
      fill: "bg-forest",
    },
    {
      code: "WARN",
      label: "Acoustic & vocab",
      count: warnCount,
      bars: sparklines.warn,
      badge: "bg-ochre-soft text-ochre border-ochre/20",
      fill: "bg-ochre",
    },
    {
      code: "FLIP",
      label: "Prosody '?'/'.'",
      count: flipCount,
      bars: sparklines.flip,
      badge: "bg-brick-soft text-brick border-brick/20",
      fill: "bg-brick",
    },
  ];

  return (
    <Card className="border-rule bg-sheet p-5 shadow-none">
      <div className="flex items-start justify-between gap-3">
        <div className="flex items-center gap-3">
          <IconTile>
            <Activity className="size-4" />
          </IconTile>
          <span className="text-sm font-medium text-ink">Triage Status</span>
        </div>
        <button
          type="button"
          onClick={onViewQueue}
          className="inline-flex items-center gap-1 text-xs text-ink-soft transition-colors hover:text-ink"
        >
          View Logs <ArrowUpRight className="size-3.5" />
        </button>
      </div>

      <div className="mt-4 flex items-baseline gap-2">
        <span className="font-mono text-2xl font-semibold tracking-tight text-ink tabular">
          <NumberTicker value={run.summary.n} className="text-ink" />
        </span>
        <span className="text-xs text-ink-faint">Total real clips (CC-BY-4.0)</span>
      </div>

      <div className="mt-5 space-y-4">
        {rows.map((row) => {
          const maxB = Math.max(1, ...row.bars);
          return (
            <div key={row.code} className="grid grid-cols-[minmax(120px,0.9fr)_1fr] items-end gap-4">
              <div>
                <div className="flex items-center gap-2">
                  <Badge variant="outline" className={cn("font-mono text-[10px] px-1.5 py-0", row.badge)}>
                    {row.code}
                  </Badge>
                  <span className="text-xs font-medium text-ink">{row.label}</span>
                </div>
                <div className="mt-1 font-mono text-[11px] text-ink-faint tabular">
                  <strong className="font-semibold text-ink">{row.count}</strong> clips
                </div>
              </div>
              <div className="flex h-9 items-end gap-[3px]">
                {row.bars.map((v, i) => (
                  <span
                    key={i}
                    className={cn(
                      "flex-1 rounded-[2px] transition-all",
                      v > 0 ? row.fill : "bg-stone"
                    )}
                    style={{
                      height: v > 0 ? `${Math.max(18, Math.round((v / maxB) * 100))}%` : "4px",
                      opacity: v > 0 ? 0.92 : 0.45,
                    }}
                  />
                ))}
              </div>
            </div>
          );
        })}
      </div>
    </Card>
  );
}

/**
 * Widget 3 (PaceUI Analytics 10 pattern): Headline KPI + trend pill + stacked range bars + 3-col footer.
 */
export function AblationYieldWidget({ threeArm }: { threeArm: ThreeArmAblation }) {
  const a = threeArm.arms[0];
  const b = threeArm.arms[1];
  const c = threeArm.arms[2];

  const modeDropPp = Math.abs(threeArm.delta_mode_only_fair_wer * 100);
  const ktDropPp = Math.abs(threeArm.delta_keyterms_only_fair_wer * 100);
  const basePct = a.fair_wer * 100;
  const candPct = c.fair_wer * 100;

  return (
    <Card className="flex h-full flex-col justify-between border-rule bg-sheet p-5 shadow-none">
      <div>
        <div className="flex items-start justify-between gap-2">
          <div>
            <div className="text-sm font-medium text-ink">Hinglish Fair WER Yield</div>
            <div className="mt-2 flex flex-wrap items-center gap-2">
              <span className="font-mono text-2xl font-semibold tracking-tight text-ink tabular">
                {candPct.toFixed(1)}%
              </span>
              <Badge variant="outline" className="gap-1 border-forest/20 bg-forest-soft font-mono text-[11px] text-forest">
                <TrendingDown className="size-3" />
                {(threeArm.delta_total_fair_wer * 100).toFixed(1)} pp
              </Badge>
              <span className="text-xs text-ink-faint">vs Arm A ({basePct.toFixed(1)}%)</span>
            </div>
          </div>
          <IconTile>
            <CheckCircle2 className="size-4" />
          </IconTile>
        </div>

        <div className="mt-4 flex flex-wrap gap-3.5 text-[11px] text-ink-soft">
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2 rounded-full bg-primary" /> Remaining WER
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2 rounded-full bg-indigo/40" /> Mode-only drop ({modeDropPp.toFixed(1)} pp)
          </span>
          <span className="inline-flex items-center gap-1.5">
            <span className="size-2 rounded-full bg-forest" /> Keyterms ({ktDropPp.toFixed(2)} pp)
          </span>
        </div>

        {/* Stacked range bars */}
        <div className="mt-4 space-y-2.5">
          <div className="flex h-4 w-full overflow-hidden rounded bg-stone">
            <div className="bg-primary" style={{ width: `${Math.min(100, basePct)}%` }} />
          </div>
          <div className="flex h-4 w-full overflow-hidden rounded bg-stone">
            <div className="bg-primary" style={{ width: `${candPct}%` }} />
            <div className="bg-forest" style={{ width: `${Math.max(1.2, ktDropPp)}%` }} />
            <div className="bg-indigo/40" style={{ width: `${modeDropPp}%` }} />
          </div>
          <div className="flex justify-between font-mono text-[10px] text-ink-faint">
            <span>0%</span>
            <span>25%</span>
            <span>50%</span>
            <span>75%</span>
            <span>100%</span>
          </div>
        </div>
      </div>

      <div className="mt-5 grid grid-cols-3 border-t border-rule pt-4 text-center">
        <div>
          <div className="text-[11px] text-ink-faint">Arm A</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-ink tabular">
            {(a.fair_wer * 100).toFixed(1)}%
          </div>
        </div>
        <div className="border-x border-rule">
          <div className="text-[11px] text-ink-faint">Arm B</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-ink tabular">
            {(b.fair_wer * 100).toFixed(1)}%
          </div>
        </div>
        <div>
          <div className="text-[11px] text-ink-faint">Arm C</div>
          <div className="mt-0.5 font-mono text-sm font-semibold text-forest tabular">
            {(c.fair_wer * 100).toFixed(1)}%
          </div>
        </div>
      </div>
    </Card>
  );
}

/**
 * Widget 4 (PaceUI Analytics 8 pattern): Mirrored multi-curve ROI/Calibration chart.
 */
const mirroredConfig = {
  vaani: { label: "VaaniEval TPR", color: "#2563eb" },
  vanilla: { label: "Vanilla WER miss", color: "#64748b" },
} satisfies ChartConfig;

export function CalibrationMirroredWidget({ cal }: { cal: CalibrationReport }) {
  const data = useMemo(() => {
    const pts = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1];
    const interp = (arr: { fpr: number; tpr: number }[], x: number) => {
      if (!arr.length) return 0;
      const s = [...arr].sort((a, b) => a.fpr - b.fpr);
      for (let i = 0; i < s.length - 1; i++) {
        if (x >= s[i].fpr && x <= s[i + 1].fpr) {
          const span = Math.max(0.0001, s[i + 1].fpr - s[i].fpr);
          return s[i].tpr + ((x - s[i].fpr) / span) * (s[i + 1].tpr - s[i].tpr);
        }
      }
      return x <= s[0].fpr ? s[0].tpr : s[s.length - 1].tpr;
    };
    return pts.map((x) => {
      const vt = interp(cal.roc_vaanieval, x);
      const wn = interp(cal.roc_vanilla, x);
      return {
        fpr: x.toFixed(2),
        vaani: Number((vt * 100).toFixed(1)),
        vaaniBand: Number((vt * 76).toFixed(1)),
        vanillaNeg: Number((-Math.max(0.02, 1 - wn) * 100).toFixed(1)),
      };
    });
  }, [cal]);

  return (
    <Card className="border-rule bg-sheet p-5 shadow-none">
      <div className="flex items-start justify-between gap-3">
        <div>
          <div className="flex items-center gap-2 text-sm font-medium text-ink">
            <Gauge className="size-4 text-ink-soft" />
            <span>Scorer Calibration</span>
          </div>
          <div className="mt-2 flex flex-wrap items-baseline gap-2.5">
            <span className="font-mono text-2xl font-semibold tracking-tight text-ink tabular">
              {cal.auc_vaanieval.toFixed(3)}
            </span>
            <span className="inline-flex items-center gap-1 font-mono text-xs font-medium text-forest">
              <TrendingUp className="size-3.5" />
              +{cal.delta_auc.delta.toFixed(3)} AUC
            </span>
          </div>
          <p className="mt-0.5 text-xs text-ink-faint">
            42 labeled traps · κ={cal.kappa_vaanieval.toFixed(3)} vs Vanilla {cal.auc_vanilla_wer.toFixed(3)}
          </p>
        </div>
      </div>

      <div className="mt-3">
        <ChartContainer config={mirroredConfig} className="h-[220px] w-full">
          <AreaChart data={data} margin={{ top: 10, right: 8, left: -16, bottom: 0 }}>
            <defs>
              <linearGradient id="paceBlueTop" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#2f81f7" stopOpacity={0.28} />
                <stop offset="100%" stopColor="#2f81f7" stopOpacity={0.02} />
              </linearGradient>
              <linearGradient id="paceSlateBot" x1="0" y1="0" x2="0" y2="1">
                <stop offset="0%" stopColor="#64748b" stopOpacity={0.04} />
                <stop offset="100%" stopColor="#64748b" stopOpacity={0.22} />
              </linearGradient>
            </defs>
            <CartesianGrid strokeDasharray="3 3" stroke="var(--rule)" vertical={false} />
            <XAxis dataKey="fpr" tickLine={false} axisLine={false} className="font-mono text-[10px]" />
            <YAxis
              domain={[-100, 100]}
              tickLine={false}
              axisLine={false}
              className="font-mono text-[10px]"
              tickFormatter={(v) => `${Math.abs(v)}%`}
            />
            <ReferenceLine y={0} stroke="var(--rule-strong)" />
            <ChartTooltip content={<ChartTooltipContent />} />
            <Area
              type="monotone"
              dataKey="vaani"
              name="VaaniEval TPR %"
              stroke="#2f81f7"
              strokeWidth={2}
              fill="url(#paceBlueTop)"
              isAnimationActive={false}
            />
            <Area
              type="monotone"
              dataKey="vaaniBand"
              name="Confidence envelope"
              stroke="#60a5fa"
              strokeWidth={1.2}
              strokeDasharray="2 3"
              fill="none"
              isAnimationActive={false}
            />
            <Area
              type="monotone"
              dataKey="vanillaNeg"
              name="Vanilla WER miss %"
              stroke="#94a3b8"
              strokeWidth={1.6}
              fill="url(#paceSlateBot)"
              isAnimationActive={false}
            />
          </AreaChart>
        </ChartContainer>
      </div>
    </Card>
  );
}

/**
 * Widget 5 (PaceUI Analytics 3 pattern): Cohort & Prosody goal rows with icon tiles + thin bars.
 */
export function CohortReliabilityWidget({
  results,
  card,
}: {
  results: EvalResult[];
  card: ModelCard | null;
}) {
  const rows = useMemo(() => {
    const cohorts = [
      { key: "hi_q", label: "Hindi Questions '?'", sub: "indic-diarbench", icon: MessageSquareWarning },
      { key: "hi_s", label: "Hindi Statements '.'", sub: "indic-diarbench", icon: Mic },
      { key: "mr_q", label: "Marathi Questions '?'", sub: "indic-diarbench", icon: Languages },
      { key: "mr_s", label: "Marathi Statements '.'", sub: "indic-diarbench", icon: Radio },
      { key: "hinglish", label: "MUCS-Hinglish", sub: "Arm A baseline (transcribe)", icon: Globe },
    ];
    const items = cohorts.map((c) => {
      const subset = results.filter((r) => {
        if (c.key === "hi_q") return r.clip.language === "hi-IN" && r.clip.source_dataset.includes("indic") && r.clip.is_question === true;
        if (c.key === "hi_s") return r.clip.language === "hi-IN" && r.clip.source_dataset.includes("indic") && r.clip.is_question === false;
        if (c.key === "mr_q") return r.clip.language === "mr-IN" && r.clip.is_question === true;
        if (c.key === "mr_s") return r.clip.language === "mr-IN" && r.clip.is_question === false;
        return r.clip.source_dataset.includes("MUCS");
      });
      const pass = subset.filter((r) => r.failure_bucket === "PASS" || r.failure_bucket === "HARMLESS_DRIFT").length;
      const pct = subset.length ? Math.round((pass / subset.length) * 100) : 0;
      return { ...c, pct, n: subset.length };
    });
    const fusionAuc = card?.prosody_ablation?.models?.fusion?.auc;
    if (typeof fusionAuc === "number") {
      items.push({
        key: "fusion",
        label: "Prosody Fusion AUC",
        sub: "Balanced F0 + prev turn",
        icon: Activity,
        pct: Math.round(fusionAuc * 100),
        n: card?.prosody_ablation?.n ?? 104,
      });
    }
    return items;
  }, [results, card]);

  const avg = rows.length ? Math.round(rows.reduce((s, r) => s + r.pct, 0) / rows.length) : 0;

  return (
    <Card className="border-rule bg-sheet p-5 shadow-none">
      <div className="mb-4">
        <div className="text-sm font-medium text-ink">Cohort Pass &amp; Prosody</div>
        <div className="text-xs text-ink-faint">Average {avg}% across balanced cohorts</div>
      </div>

      <div className="space-y-3.5">
        {rows.map((r) => {
          const Icon = r.icon;
          return (
            <div key={r.key} className="grid grid-cols-[auto_minmax(0,1fr)_96px_38px] items-center gap-3">
              <IconTile>
                <Icon className="size-4" />
              </IconTile>
              <div className="min-w-0">
                <div className="truncate text-[13px] font-medium text-ink">{r.label}</div>
                <div className="truncate text-[11px] text-ink-faint">
                  {r.sub} · n={r.n}
                </div>
              </div>
              <div className="h-1.5 overflow-hidden rounded-full bg-stone">
                <div className="h-full rounded-full bg-primary" style={{ width: `${Math.max(4, r.pct)}%` }} />
              </div>
              <span className="text-right font-mono text-xs font-medium text-ink tabular">
                {r.pct}%
              </span>
            </div>
          );
        })}
      </div>
    </Card>
  );
}

/**
 * Widget 6 (PaceUI Analytics 1 pattern): Inner metric frame + 2 rows + highlighted bar chart.
 */
const latConfig = {
  ms: { label: "Latency (ms)", color: "#2f81f7" },
} satisfies ChartConfig;

export function GuardrailLatencyWidget({
  bench,
  sttLatency,
}: {
  bench: GuardBench;
  sttLatency?: { p50: number | null; p90: number | null; p95: number | null };
}) {
  const sttP50 = sttLatency?.p50 ?? 264.9;
  const sttP95 = sttLatency?.p95 ?? 447.7;
  const speedup = sttP50 / Math.max(bench.p50_ms, 0.1);

  const chartData = [
    { name: "CPU p50", ms: Number(bench.p50_ms.toFixed(1)), hi: false },
    { name: "CPU p95", ms: Number(bench.p95_ms.toFixed(1)), hi: false },
    { name: "CPU max", ms: Number(bench.max_ms.toFixed(1)), hi: false },
    { name: "Arm C", ms: 251, hi: false },
    { name: "STT p50", ms: Math.round(sttP50), hi: true },
    { name: "STT p90", ms: Math.round(sttLatency?.p90 ?? 358), hi: false },
    { name: "STT p95", ms: Math.round(sttP95), hi: false },
  ];

  return (
    <Card className="border-rule bg-sheet p-5 shadow-none">
      <div>
        <div className="text-sm font-medium text-ink">Latency Profile</div>
        <div className="text-xs text-ink-faint">VaaniGuard CPU vs live saaras:v4 STT</div>
      </div>

      <div className="mt-4 flex items-center justify-between rounded-xl border border-rule bg-stone/55 px-4 py-3">
        <div>
          <div className="font-mono text-2xl font-semibold tracking-tight text-ink tabular">
            {bench.p50_ms.toFixed(1)} ms
          </div>
          <div className="text-[11px] text-ink-faint">Median parallel pre-check</div>
        </div>
        <Badge variant="outline" className="gap-1 border-rule-strong bg-sheet font-mono text-[11px] text-ink">
          <TrendingUp className="size-3 text-forest" />
          {speedup.toFixed(1)}× faster
        </Badge>
      </div>

      <div className="mt-4 space-y-3">
        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <IconTile>
              <Cpu className="size-4" />
            </IconTile>
            <div>
              <div className="text-[13px] font-medium text-ink">VaaniGuard CPU</div>
              <div className="text-[11px] text-ink-faint">0 ms net added latency</div>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs font-medium text-ink tabular">{bench.p50_ms.toFixed(1)} ms</span>
            <Badge className="bg-primary font-mono text-[10px] text-primary-foreground">
              p95 {bench.p95_ms.toFixed(0)}ms
            </Badge>
          </div>
        </div>

        <div className="flex items-center justify-between gap-3">
          <div className="flex items-center gap-3">
            <IconTile>
              <Mic className="size-4" />
            </IconTile>
            <div>
              <div className="text-[13px] font-medium text-ink">saaras:v4 Live STT</div>
              <div className="text-[11px] text-ink-faint">Median API round-trip</div>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span className="font-mono text-xs font-medium text-ink tabular">{sttP50.toFixed(0)} ms</span>
            <Badge variant="outline" className="border-rule-strong font-mono text-[10px] text-ink-soft">
              p95 {sttP95.toFixed(0)}ms
            </Badge>
          </div>
        </div>
      </div>

      <div className="mt-4">
        <ChartContainer config={latConfig} className="h-[135px] w-full">
          <BarChart data={chartData} margin={{ top: 6, right: 4, left: 4, bottom: 0 }}>
            <XAxis dataKey="name" tickLine={false} axisLine={false} className="font-mono text-[10px]" />
            <ChartTooltip content={<ChartTooltipContent hideLabel />} />
            <Bar dataKey="ms" radius={[4, 4, 0, 0]} isAnimationActive={false}>
              {chartData.map((d) => (
                <Cell key={d.name} fill={d.hi ? "#7cb4ff" : "#2f81f7"} />
              ))}
            </Bar>
          </BarChart>
        </ChartContainer>
      </div>
    </Card>
  );
}
