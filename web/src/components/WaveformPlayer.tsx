import React, { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";
import { cn } from "@/lib/utils";

function seededBars(seedStr: string, count: number): number[] {
  let h = 2166136261;
  for (let i = 0; i < seedStr.length; i++) {
    h ^= seedStr.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  const out: number[] = [];
  for (let i = 0; i < count; i++) {
    h ^= i + 0x9e3779b9;
    h = Math.imul(h, 16777619);
    const n = ((h >>> 0) % 1000) / 1000;
    const env = Math.sin((i / Math.max(count - 1, 1)) * Math.PI) * 0.45 + 0.55;
    out.push(Math.max(0.14, Math.min(1, (0.28 + n * 0.72) * env)));
  }
  return out;
}

function formatTime(s: number): string {
  if (!Number.isFinite(s) || s < 0) return "0:00";
  const m = Math.floor(s / 60);
  const sec = Math.floor(s % 60);
  return `${m}:${String(sec).padStart(2, "0")}`;
}

export function WaveformPlayer({
  src,
  barCount = 48,
  label,
  compact = false,
  className,
}: {
  src: string;
  barCount?: number;
  label?: string;
  compact?: boolean;
  className?: string;
}) {
  const audioRef = useRef<HTMLAudioElement>(null);
  const [playing, setPlaying] = useState(false);
  const [current, setCurrent] = useState(0);
  const [duration, setDuration] = useState(0);
  const fallbackBars = useMemo(() => seededBars(src, barCount), [src, barCount]);
  const [bars, setBars] = useState<number[]>(fallbackBars);

  useEffect(() => {
    setBars(fallbackBars);
    setPlaying(false);
    setCurrent(0);
    setDuration(0);

    let cancelled = false;
    const AC = window.AudioContext || (window as unknown as { webkitAudioContext?: typeof AudioContext }).webkitAudioContext;
    if (!AC) return;

    fetch(src)
      .then((r) => (r.ok ? r.arrayBuffer() : null))
      .then((buf) => {
        if (!buf || cancelled) return null;
        const ctx = new AC();
        return ctx
          .decodeAudioData(buf)
          .then((decoded) => {
            if (cancelled) return;
            const raw = decoded.getChannelData(0);
            const block = Math.max(1, Math.floor(raw.length / barCount));
            const peaks: number[] = [];
            let maxPeak = 0.001;
            for (let i = 0; i < barCount; i++) {
              let sum = 0;
              const start = i * block;
              for (let j = 0; j < block; j += 4) {
                const v = Math.abs(raw[start + j] || 0);
                if (v > sum) sum = v;
              }
              peaks.push(sum);
              if (sum > maxPeak) maxPeak = sum;
            }
            setBars(peaks.map((p) => Math.max(0.1, Math.min(1, p / maxPeak))));
            setDuration((prev) => prev || decoded.duration);
          })
          .finally(() => {
            ctx.close().catch(() => {});
          });
      })
      .catch(() => {});

    return () => {
      cancelled = true;
    };
  }, [src, barCount, fallbackBars]);

  function toggle() {
    const el = audioRef.current;
    if (!el) return;
    if (el.paused) el.play().catch(() => {});
    else el.pause();
  }

  function scrub(e: React.MouseEvent<HTMLDivElement>) {
    const el = audioRef.current;
    if (!el || !duration) return;
    const rect = e.currentTarget.getBoundingClientRect();
    const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(rect.width, 1)));
    el.currentTime = frac * duration;
    setCurrent(el.currentTime);
  }

  const progress = duration > 0 ? Math.min(1, current / duration) : 0;

  return (
    <div
      className={cn(
        "grid grid-cols-[auto_minmax(0,1fr)_auto] items-center rounded-lg border border-rule bg-sheet",
        compact ? "gap-2 px-2 py-1.5" : "gap-3 px-3 py-2",
        className
      )}
    >
      <audio
        ref={audioRef}
        src={src}
        preload="metadata"
        onLoadedMetadata={(e) => setDuration(e.currentTarget.duration || 0)}
        onTimeUpdate={(e) => setCurrent(e.currentTarget.currentTime || 0)}
        onPlay={() => setPlaying(true)}
        onPause={() => setPlaying(false)}
        onEnded={() => {
          setPlaying(false);
          setCurrent(0);
        }}
      />
      <button
        type="button"
        onClick={toggle}
        aria-label={playing ? "Pause audio" : "Play audio"}
        className={cn(
          "flex shrink-0 items-center justify-center rounded-full text-paper transition-colors",
          playing ? "bg-terracotta" : "bg-ink hover:bg-terracotta",
          compact ? "size-6" : "size-8"
        )}
      >
        {playing ? (
          <Pause className={compact ? "size-3" : "size-3.5"} />
        ) : (
          <Play className={cn(compact ? "size-3" : "size-3.5", "ml-0.5")} />
        )}
      </button>

      <div
        onClick={scrub}
        role="slider"
        aria-label={label || "Audio playback progress"}
        aria-valuemin={0}
        aria-valuemax={Math.round(duration)}
        aria-valuenow={Math.round(current)}
        tabIndex={0}
        className={cn(
          "flex min-w-0 cursor-pointer items-center",
          compact ? "h-5 gap-[2px]" : "h-7 gap-[2.5px]"
        )}
      >
        {bars.map((amp, i) => {
          const played = i / Math.max(bars.length - 1, 1) <= progress && current > 0;
          return (
            <span
              key={i}
              className={cn(
                "min-w-[2px] flex-1 rounded-full transition-colors",
                played ? "bg-terracotta" : "bg-rule-strong/75 hover:bg-ink-faint"
              )}
              style={{ height: `${Math.round(amp * 100)}%` }}
            />
          );
        })}
      </div>

      <span className="hidden whitespace-nowrap font-mono text-[11px] tabular text-ink-faint sm:inline">
        {formatTime(current)} / {formatTime(duration)}
      </span>
    </div>
  );
}
