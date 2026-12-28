import React from "react";

/**
 * VaaniEval brand mark — ascending Fourier frequency bars with diagonal calibration slice
 * and cobalt threshold cap (generated with Nano Banana, 100% original).
 */
export function VaaniLogo({ size = 26 }: { size?: number }) {
  return (
    <img
      src="/logo.png"
      width={size}
      height={size}
      alt="VaaniEval"
      className="block shrink-0 rounded-[7px]"
    />
  );
}
