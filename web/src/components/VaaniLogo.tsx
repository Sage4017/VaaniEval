import React from "react";

/**
 * Custom geometric VaaniEval mark.
 * Sharp "V" tuning contour + evaluation axis + pitch-inflection datum node.
 */
export function VaaniLogo({ size = 24 }: { size?: number }) {
  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 32 32"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-hidden="true"
      className="block shrink-0"
    >
      <path
        d="M5.5 7.5L16 26L26.5 7.5"
        stroke="currentColor"
        strokeWidth="2.6"
        strokeLinecap="square"
        strokeLinejoin="miter"
      />
      <line
        x1="16"
        y1="6.5"
        x2="16"
        y2="17"
        stroke="currentColor"
        strokeWidth="1.6"
        strokeLinecap="square"
        opacity="0.88"
      />
      <line
        x1="11.5"
        y1="11.5"
        x2="11.5"
        y2="16"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="square"
        opacity="0.42"
      />
      <circle cx="20.75" cy="11.5" r="2.6" fill="var(--primary)" />
    </svg>
  );
}
