import React from "react";
import { motion } from "framer-motion";

/**
 * Minimal editorial underline navigation using Framer Motion layoutId.
 * Zero pill boxes, zero glow.
 */
export function UnderlineTabs<T extends string>({
  items,
  active,
  onChange,
}: {
  items: { key: T; label: string; count?: number }[];
  active: T;
  onChange: (key: T) => void;
}) {
  return (
    <nav className="nav-tabs" role="tablist" aria-label="Primary sections">
      {items.map((item) => {
        const isActive = item.key === active;
        return (
          <button
            key={item.key}
            role="tab"
            aria-selected={isActive}
            className={`nav-tab ${isActive ? "active" : ""}`}
            onClick={() => onChange(item.key)}
          >
            <span>{item.label}</span>
            {typeof item.count === "number" && <span className="nav-count">{item.count}</span>}
            {isActive && (
              <motion.span
                layoutId="vaani-underline"
                className="nav-underline"
                transition={{ type: "spring", stiffness: 460, damping: 38 }}
              />
            )}
          </button>
        );
      })}
    </nav>
  );
}

/**
 * UI Principle #3: Actionable empty state (subtle icon + clear status + 1-line helper + 1 CTA).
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
