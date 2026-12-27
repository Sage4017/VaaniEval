import React, { useMemo } from "react";
import { motion } from "framer-motion";

/**
 * ReactBits BlurText — adapted for crisp archival editorial typography.
 * Animates words gently from soft blur into razor-sharp focus on mount.
 */
export function BlurText({
  text,
  accentWord,
  className = "",
  delayMs = 32,
}: {
  text: string;
  accentWord?: string;
  className?: string;
  delayMs?: number;
}) {
  const words = useMemo(() => text.split(" "), [text]);
  return (
    <h1 className={className} aria-label={text}>
      {words.map((word, idx) => {
        const clean = word.replace(/[.,?!]/g, "").toLowerCase();
        const isAccent = accentWord && clean === accentWord.toLowerCase();
        return (
          <motion.span
            key={`${word}-${idx}`}
            initial={{ opacity: 0.25, filter: "blur(3px)", y: 6 }}
            animate={{ opacity: 1, filter: "blur(0px)", y: 0 }}
            transition={{
              duration: 0.34,
              delay: idx * (delayMs / 1000),
              ease: [0.22, 1, 0.36, 1],
            }}
            style={{ display: "inline-block", marginRight: idx === words.length - 1 ? 0 : "0.24em" }}
          >
            {isAccent ? <em>{word}</em> : word}
          </motion.span>
        );
      })}
    </h1>
  );
}
