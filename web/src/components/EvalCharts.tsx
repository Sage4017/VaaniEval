import React, { useMemo } from "react";
import {
  Area,
  AreaChart,
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  XAxis,
  YAxis,
} from "recharts";
import {
  ChartContainer,
  ChartTooltip,
  ChartTooltipContent,
  type ChartConfig,
} from "@/components/ui/chart";

const rocConfig = {
  vaanieval: { label: "VaaniEval", color: "#c2410c" },
  vanilla: { label: "Vanilla WER", color: "#8c857a" },
} satisfies ChartConfig;

export function RocChart({
  vanilla,
  vaanieval,
}: {
  vanilla: { fpr: number; tpr: number }[];
  vaanieval: { fpr: number; tpr: number }[];
}) {
  const data = useMemo(() => {
    const grid = [0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1];
    const interp = (pts: { fpr: number; tpr: number }[], x: number) => {
      if (!pts.length) return 0;
      const sorted = [...pts].sort((a, b) => a.fpr - b.fpr);
      for (let i = 0; i < sorted.length - 1; i++) {
        const a = sorted[i];
        const b = sorted[i + 1];
        if (x >= a.fpr && x <= b.fpr) {
          const span = Math.max(0.0001, b.fpr - a.fpr);
          return a.tpr + ((x - a.fpr) / span) * (b.tpr - a.tpr);
        }
      }
      return x <= sorted[0].fpr ? sorted[0].tpr : sorted[sorted.length - 1].tpr;
    };
    return grid.map((fpr) => ({
      fpr: Number(fpr.toFixed(2)),
      vaanieval: Number(interp(vaanieval, fpr).toFixed(3)),
      vanilla: Number(interp(vanilla, fpr).toFixed(3)),
    }));
  }, [vanilla, vaanieval]);

  return (
    <ChartContainer config={rocConfig} className="h-[248px] w-full">
      <AreaChart data={data} margin={{ top: 10, right: 12, left: -14, bottom: 4 }}>
        <defs>
          <linearGradient id="vaaniRocFill" x1="0" y1="0" x2="0" y2="1">
            <stop offset="5%" stopColor="#c2410c" stopOpacity={0.22} />
            <stop offset="95%" stopColor="#c2410c" stopOpacity={0.01} />
          </linearGradient>
        </defs>
        <CartesianGrid strokeDasharray="3 3" stroke="#e0dad0" vertical={false} />
        <XAxis
          dataKey="fpr"
          type="number"
          domain={[0, 1]}
          tickLine={false}
          axisLine={false}
          className="font-mono text-[11px]"
          tickFormatter={(v) => v.toFixed(1)}
        />
        <YAxis
          domain={[0, 1]}
          tickLine={false}
          axisLine={false}
          className="font-mono text-[11px]"
          tickFormatter={(v) => v.toFixed(1)}
        />
        <ChartTooltip content={<ChartTooltipContent indicator="line" />} />
        <Area
          type="monotone"
          dataKey="vaanieval"
          stroke="#c2410c"
          strokeWidth={2.2}
          fill="url(#vaaniRocFill)"
          dot={false}
          isAnimationActive={false}
        />
        <Line
          type="monotone"
          dataKey="vanilla"
          stroke="#8c857a"
          strokeWidth={1.7}
          strokeDasharray="4 4"
          dot={false}
          isAnimationActive={false}
        />
      </AreaChart>
    </ChartContainer>
  );
}

const armConfig = {
  fairWer: { label: "Fair WER (%)", color: "#c2410c" },
} satisfies ChartConfig;

export function ThreeArmChart({
  arms,
}: {
  arms: { key: string; label: string; fair_wer: number; lat_p50_ms: number }[];
}) {
  const data = arms.map((a, idx) => ({
    name: idx === 0 ? "Arm A · transcribe" : idx === 1 ? "Arm B · codemix" : "Arm C · +keyterms",
    fairWer: Number((a.fair_wer * 100).toFixed(1)),
    latency: Math.round(a.lat_p50_ms),
    fill: idx === 0 ? "#b8b0a2" : idx === 1 ? "#161513" : "#c2410c",
  }));

  return (
    <ChartContainer config={armConfig} className="h-[190px] w-full">
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 20, left: 4, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e0dad0" horizontal={false} />
        <XAxis
          type="number"
          domain={[0, 80]}
          tickLine={false}
          axisLine={false}
          tickFormatter={(v) => `${v}%`}
          className="font-mono text-[11px]"
        />
        <YAxis
          type="category"
          dataKey="name"
          width={126}
          tickLine={false}
          axisLine={false}
          className="text-[12px]"
        />
        <ChartTooltip content={<ChartTooltipContent hideLabel />} />
        <Bar dataKey="fairWer" radius={[0, 5, 5, 0]} barSize={22} isAnimationActive={false}>
          {data.map((entry) => (
            <Cell key={entry.name} fill={entry.fill} />
          ))}
        </Bar>
      </BarChart>
    </ChartContainer>
  );
}

const prosodyConfig = {
  auc: { label: "AUC", color: "#1f6b43" },
} satisfies ChartConfig;

export function ProsodyBarChart({
  models,
}: {
  models: { name: string; auc: number }[];
}) {
  const data = models.map((m, i) => ({
    name: m.name
      .replace("Text + Prev-Turn Only", "Text + context")
      .replace("Fusion (Fourier F0 + Context)", "Fusion (F0 + ctx)")
      .replace("Fourier F0 Prosody Only", "Fourier F0 only")
      .replace("Language-ID Cheat Check", "Lang cheat audit"),
    auc: Number(m.auc.toFixed(3)),
    fill: i === 0 ? "#1f6b43" : i === 3 ? "#b8b0a2" : "#161513",
  }));

  return (
    <ChartContainer config={prosodyConfig} className="h-[200px] w-full">
      <BarChart data={data} layout="vertical" margin={{ top: 4, right: 16, left: 4, bottom: 4 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e0dad0" horizontal={false} />
        <XAxis
          type="number"
          domain={[0, 1]}
          tickLine={false}
          axisLine={false}
          className="font-mono text-[11px]"
        />
        <YAxis
          type="category"
          dataKey="name"
          width={118}
          tickLine={false}
          axisLine={false}
          className="text-[12px]"
        />
        <ReferenceLine x={0.5} stroke="#c7bfb0" strokeDasharray="3 3" />
        <ChartTooltip content={<ChartTooltipContent hideLabel />} />
        <Bar dataKey="auc" radius={[0, 5, 5, 0]} barSize={20} isAnimationActive={false}>
          {data.map((entry) => (
            <Cell key={entry.name} fill={entry.fill} />
          ))}
        </Bar>
      </BarChart>
    </ChartContainer>
  );
}

const f0Config = {
  st: { label: "F0 (semitones)", color: "#23408a" },
} satisfies ChartConfig;

export function F0ContourChart({
  times,
  contourSt,
  isQuestion,
}: {
  times: number[];
  contourSt: number[];
  isQuestion: boolean | null;
}) {
  if (!contourSt.length) {
    return (
      <div className="rounded-md border border-dashed border-rule bg-paper px-3 py-4 text-center font-mono text-xs text-ink-faint">
        Unvoiced or too noisy for F0 contour
      </div>
    );
  }
  const color = isQuestion ? "#60a5fa" : "#22c55e";
  const data = contourSt.map((st, i) => ({
    t: Number((times[i] ?? i * 0.02).toFixed(2)),
    st: Number(st.toFixed(2)),
  }));
  return (
    <ChartContainer config={{ st: { label: "F0 (st)", color } }} className="h-[132px] w-full">
      <LineChart data={data} margin={{ top: 8, right: 8, left: -24, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--rule)" vertical={false} />
        <XAxis dataKey="t" tickLine={false} axisLine={false} className="font-mono text-[10px]" tickFormatter={(v) => `${v}s`} />
        <YAxis tickLine={false} axisLine={false} className="font-mono text-[10px]" />
        <ReferenceLine y={0} stroke="var(--rule-strong)" strokeDasharray="3 3" />
        <ChartTooltip content={<ChartTooltipContent hideLabel />} />
        <Line type="monotone" dataKey="st" stroke={color} strokeWidth={2} dot={false} isAnimationActive={false} />
      </LineChart>
    </ChartContainer>
  );
}

const psdConfig = {
  db: { label: "PSD (dB)", color: "#2f81f7" },
} satisfies ChartConfig;

export function PsdMiniChart({ freqs, db }: { freqs: number[]; db: number[] }) {
  if (!freqs.length || !db.length) return null;
  const data = freqs.map((f, i) => ({
    hz: Math.round(f),
    db: Number((db[i] ?? 0).toFixed(1)),
  }));
  return (
    <ChartContainer config={psdConfig} className="h-[118px] w-full">
      <AreaChart data={data} margin={{ top: 6, right: 8, left: -24, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="var(--rule)" vertical={false} />
        <XAxis dataKey="hz" tickLine={false} axisLine={false} className="font-mono text-[10px]" />
        <YAxis tickLine={false} axisLine={false} className="font-mono text-[10px]" />
        <ChartTooltip content={<ChartTooltipContent hideLabel />} />
        <Area
          type="monotone"
          dataKey="db"
          stroke="#2f81f7"
          strokeWidth={1.8}
          fill="rgba(47,129,247,0.16)"
          dot={false}
          isAnimationActive={false}
        />
      </AreaChart>
    </ChartContainer>
  );
}
