import React from "react";
import { motion, useScroll, useSpring } from "framer-motion";

/**
 * PaceUI ScrollProgress — razor-thin terracotta reading rule pinned along the
 * top edge of the sticky header.
 */
export function ScrollProgress() {
  const { scrollYProgress } = useScroll();
  const scaleX = useSpring(scrollYProgress, {
    stiffness: 300,
    damping: 36,
    restDelta: 0.001,
  });

  return <motion.div className="scroll-progress" style={{ scaleX }} aria-hidden="true" />;
}
