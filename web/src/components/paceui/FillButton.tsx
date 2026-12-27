import React from "react";

/**
 * PaceUI FillButton — crisp ink-to-terracotta liquid hover fill.
 */
export function FillButton({
  children,
  onClick,
  variant = "solid",
  className = "",
  type = "button",
}: {
  children: React.ReactNode;
  onClick?: () => void;
  variant?: "solid" | "outline";
  className?: string;
  type?: "button" | "submit";
}) {
  return (
    <button
      type={type}
      onClick={onClick}
      className={`fill-btn fill-btn-${variant} ${className}`}
    >
      <span className="fill-btn-bg" aria-hidden="true" />
      <span className="fill-btn-label">{children}</span>
    </button>
  );
}
