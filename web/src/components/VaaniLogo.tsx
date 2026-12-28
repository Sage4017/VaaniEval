import React from "react";

/**
 * VaaniEval geometric brand mark — dual-chevron acoustic V prism.
 * Auto-adapts cleanly across light and dark themes via CSS tokens.
 */
export function VaaniLogo({ size = 26 }: { size?: number }) {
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
      <rect width="32" height="32" rx="8" fill="var(--ink)" />
      <path d="M6.5 9L16 24.5L25.5 9H21L16 17.5L11 9H6.5Z" fill="var(--paper)" />
      <path d="M12.2 9L16 15.2L19.8 9H12.2Z" fill="var(--paper)" fillOpacity="0.32" />
    </svg>
  );
}
