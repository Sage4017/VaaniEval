import React, { useRef } from "react";
import { motion, useScroll, useSpring } from "framer-motion";

/**
 * Aceternity TracingBeam — delicate hairline scroll progress rail in the left
 * gutter of the Overview research narrative (warm terracotta on parchment).
 */
export function TracingBeam({ children }: { children: React.ReactNode }) {
  const ref = useRef<HTMLDivElement>(null);
  const { scrollYProgress } = useScroll({
    target: ref,
    offset: ["start start", "end end"],
  });
  const scaleY = useSpring(scrollYProgress, {
    stiffness: 260,
    damping: 34,
    restDelta: 0.001,
  });

  return (
    <div ref={ref} className="tracing-beam-wrap">
      <div className="tracing-rail" aria-hidden="true">
        <span className="tracing-node" />
        <div className="tracing-track">
          <motion.div className="tracing-fill" style={{ scaleY, transformOrigin: "top" }} />
        </div>
      </div>
      <div className="tracing-content">{children}</div>
    </div>
  );
}
