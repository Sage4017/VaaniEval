import React, { useEffect, useRef, useState } from "react";
import { animate, motion, useInView } from "framer-motion";

/**
 * Aceternity-inspired cursor-tracking Spotlight Card.
 * Renders a razor-thin specular radial glow along the card border and surface.
 */
export function SpotlightCard({
  children,
  className = "",
  spotlightColor = "rgba(59, 130, 246, 0.16)",
  style,
  onClick,
}: {
  children: React.ReactNode;
  className?: string;
  spotlightColor?: string;
  style?: React.CSSProperties;
  onClick?: () => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [pos, setPos] = useState<{ x: number; y: number; active: boolean }>({ x: 0, y: 0, active: false });

  function handleMove(e: React.MouseEvent<HTMLDivElement>) {
    const el = ref.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    setPos({ x: e.clientX - rect.left, y: e.clientY - rect.top, active: true });
  }

  return (
    <motion.div
      ref={ref}
      onMouseMove={handleMove}
      onMouseLeave={() => setPos((p) => ({ ...p, active: false }))}
      onClick={onClick}
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.35, ease: [0.22, 1, 0.36, 1] }}
      className={`spotlight-card ${className}`}
      style={{
        ...style,
        ["--spot-x" as string]: `${pos.x}px`,
        ["--spot-y" as string]: `${pos.y}px`,
        ["--spot-color" as string]: spotlightColor,
        ["--spot-opacity" as string]: pos.active ? 1 : 0,
      }}
    >
      <div className="spotlight-glow" aria-hidden />
      <div className="spotlight-content">{children}</div>
    </motion.div>
  );
}

/**
 * PaceUI / MagicUI-inspired orbiting Border Beam for the primary hero showcase.
 */
export function BorderBeam({ children, className = "" }: { children: React.ReactNode; className?: string }) {
  return (
    <div className={`beam-wrap ${className}`}>
      <div className="beam-ring" aria-hidden />
      <div className="beam-inner">{children}</div>
    </div>
  );
}

/**
 * Subtle Aceternity-style acoustic grid + ambient radial aurora backdrop (zero purple slop).
 */
export function AcousticBackdrop() {
  return (
    <div className="acoustic-backdrop" aria-hidden>
      <div className="acoustic-grid" />
      <div className="aurora aurora-left" />
      <div className="aurora aurora-right" />
    </div>
  );
}

/**
 * ReactBits-inspired spring CountUp number ticker.
 */
export function AnimatedNumber({
  value,
  decimals = 0,
  prefix = "",
  suffix = "",
  duration = 0.85,
}: {
  value: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  duration?: number;
}) {
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true });
  const [display, setDisplay] = useState(value);

  useEffect(() => {
    if (!inView) return;
    const ctrl = animate(0, value, {
      duration,
      ease: [0.16, 1, 0.3, 1],
      onUpdate: (latest) => setDisplay(latest),
    });
    return () => ctrl.stop();
  }, [value, inView, duration]);

  return (
    <span ref={ref}>
      {prefix}
      {display.toFixed(decimals)}
      {suffix}
    </span>
  );
}

/**
 * Live audio reactive equalizer bars shown when audio is playing.
 */
export function EqualizerBars({ active = false, color = "#38bdf8" }: { active?: boolean; color?: string }) {
  const heights = [0.4, 0.85, 0.55, 1.0, 0.65, 0.9, 0.45];
  return (
    <span className={`eq-bars ${active ? "playing" : ""}`} aria-hidden>
      {heights.map((h, i) => (
        <span
          key={i}
          style={{
            background: color,
            animationDelay: `${i * 0.09}s`,
            transform: active ? undefined : `scaleY(${h * 0.42})`,
          }}
        />
      ))}
    </span>
  );
}

/**
 * PaceUI / Aceternity sliding layoutId pill tabs.
 */
export function SlidingTabs<T extends string>({
  items,
  active,
  onChange,
}: {
  items: { key: T; label: string; icon: React.ReactNode; badge?: string }[];
  active: T;
  onChange: (key: T) => void;
}) {
  return (
    <nav className="sliding-tabs" role="tablist">
      {items.map((item) => {
        const isActive = item.key === active;
        return (
          <button
            key={item.key}
            role="tab"
            aria-selected={isActive}
            className={`sliding-tab ${isActive ? "active" : ""}`}
            onClick={() => onChange(item.key)}
          >
            {isActive && (
              <motion.span
                layoutId="vaani-active-tab"
                className="sliding-tab-pill"
                transition={{ type: "spring", stiffness: 420, damping: 34 }}
              />
            )}
            <span className="sliding-tab-inner">
              {item.icon}
              <span>{item.label}</span>
              {item.badge && <span className="tab-badge">{item.badge}</span>}
            </span>
          </button>
        );
      })}
    </nav>
  );
}

/**
 * UI Principle #3: Actionable empty state (icon + title + helper + 1 primary CTA).
 */
export function ActionableEmptyState({
  icon,
  title,
  helper,
  ctaLabel,
  onAction,
}: {
  icon: React.ReactNode;
  title: string;
  helper: string;
  ctaLabel: string;
  onAction: () => void;
}) {
  return (
    <div className="empty-state">
      <div className="empty-icon">{icon}</div>
      <div className="empty-title">{title}</div>
      <div className="empty-helper">{helper}</div>
      <button className="btn primary" onClick={onAction}>
        {ctaLabel}
      </button>
    </div>
  );
}
