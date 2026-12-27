import React, { useEffect, useState } from "react";
import { animate } from "framer-motion";

/**
 * ReactBits CountUp — spring numeric ticker for the archival metric ledger.
 * Renders the target immediately when reduced motion is preferred and always
 * updates cleanly when async benchmark JSON arrives.
 */
export function CountUp({
  value,
  decimals = 0,
  prefix = "",
  suffix = "",
  duration = 0.46,
}: {
  value: number;
  decimals?: number;
  prefix?: string;
  suffix?: string;
  duration?: number;
}) {
  const [display, setDisplay] = useState(value);

  useEffect(() => {
    const prefersReduced =
      typeof window !== "undefined" &&
      window.matchMedia &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    if (prefersReduced) {
      setDisplay(value);
      return;
    }
    const startVal = value * 0.72;
    const ctrl = animate(startVal, value, {
      duration,
      ease: [0.16, 1, 0.3, 1],
      onUpdate: (latest) => setDisplay(latest),
    });
    return () => ctrl.stop();
  }, [value, duration]);

  return (
    <span className="tabular">
      {prefix}
      {display.toFixed(decimals)}
      {suffix}
    </span>
  );
}
