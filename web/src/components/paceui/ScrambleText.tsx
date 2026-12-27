import React, { useEffect, useRef, useState } from "react";

const CHARS = "0123456789.-%ABCDEF";

/**
 * PaceUI ScrambleText — restrained monospace telemetry decode on hover.
 */
export function ScrambleText({ text, className = "" }: { text: string; className?: string }) {
  const [output, setOutput] = useState(text);
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    setOutput(text);
  }, [text]);

  function run() {
    if (timerRef.current) window.clearInterval(timerRef.current);
    let step = 0;
    timerRef.current = window.setInterval(() => {
      step += 0.6;
      const next = text
        .split("")
        .map((ch, i) => {
          if (ch === " " || ch === "·" || ch === "-") return ch;
          if (i < step) return ch;
          return CHARS[(i + Math.floor(step * 3)) % CHARS.length];
        })
        .join("");
      setOutput(next);
      if (step >= text.length) {
        if (timerRef.current) window.clearInterval(timerRef.current);
        setOutput(text);
      }
    }, 28);
  }

  useEffect(() => {
    return () => {
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, []);

  return (
    <span className={className} onMouseEnter={run}>
      {output}
    </span>
  );
}
