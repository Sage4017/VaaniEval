import React, { useEffect, useMemo, useRef, useState } from "react";
import { Pause, Play } from "lucide-react";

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

/**
 * Custom archival WaveformPlayer.
 * Decodes real audio amplitude bars via Web Audio API with click-to-scrub,
 * replacing the default grey browser <audio> chrome.
 */
export function WaveformPlayer({
  src,
  barCount = 48,
  label,
  compact = false,
}: {
  src: string;
  barCount?: number;
  label?: string;
  compact?: boolean;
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
    const AC = window.AudioContext || (window as any).webkitAudioContext;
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
    if (el.paused) {
      el.play().catch(() => {});
    } else {
      el.pause();
    }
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
    <div className={`wf-player ${compact ? "wf-compact" : ""}`}>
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
        className={`wf-btn ${playing ? "is-playing" : ""}`}
        onClick={toggle}
        aria-label={playing ? "Pause audio" : "Play audio"}
      >
        {playing ? <Pause size={compact ? 11 : 13} /> : <Play size={compact ? 11 : 13} style={{ marginLeft: 1 }} />}
      </button>

      <div
        className="wf-bars"
        onClick={scrub}
        role="slider"
        aria-label={label || "Audio playback progress"}
        aria-valuemin={0}
        aria-valuemax={Math.round(duration)}
        aria-valuenow={Math.round(current)}
        tabIndex={0}
      >
        {bars.map((amp, i) => {
          const played = i / Math.max(bars.length - 1, 1) <= progress && current > 0;
          return (
            <span
              key={i}
              className={`wf-bar ${played ? "played" : ""}`}
              style={{ height: `${Math.round(amp * 100)}%` }}
            />
          );
        })}
      </div>

      <span className="wf-time mono">
        {formatTime(current)} / {formatTime(duration)}
      </span>
    </div>
  );
}
