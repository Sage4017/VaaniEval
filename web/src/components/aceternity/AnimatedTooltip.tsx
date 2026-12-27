import React, { useState } from "react";
import { AnimatePresence, motion } from "framer-motion";

/**
 * Aceternity AnimatedTooltip — understated archival paper tooltip with crisp
 * spring motion on metric labels and controls.
 */
export function AnimatedTooltip({
  label,
  detail,
  children,
}: {
  label: string;
  detail: string;
  children: React.ReactNode;
}) {
  const [open, setOpen] = useState(false);

  return (
    <span
      className="tooltip-anchor"
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
      onFocus={() => setOpen(true)}
      onBlur={() => setOpen(false)}
    >
      {children}
      <AnimatePresence>
        {open && (
          <motion.span
            initial={{ opacity: 0, y: 6, scale: 0.96 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: 4, scale: 0.97 }}
            transition={{ type: "spring", stiffness: 420, damping: 28 }}
            className="tooltip-card"
            role="tooltip"
          >
            <strong className="tooltip-title">{label}</strong>
            <span className="tooltip-desc">{detail}</span>
          </motion.span>
        )}
      </AnimatePresence>
    </span>
  );
}
