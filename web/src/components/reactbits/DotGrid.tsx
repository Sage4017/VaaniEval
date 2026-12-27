import React, { useEffect, useRef } from "react";

/**
 * ReactBits DotGrid — subtle interactive blueprint dot field tuned for warm
 * archival paper (#F7F5F0). Dots gently tint toward terracotta near the cursor.
 */
export function PaperDotGrid({
  gap = 28,
  radius = 1.05,
  proximity = 120,
}: {
  gap?: number;
  radius?: number;
  proximity?: number;
}) {
  const canvasRef = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    let raf = 0;
    const mouse = { x: -9999, y: -9999 };
    let w = 0;
    let h = 0;

    function resize() {
      const parent = canvas?.parentElement;
      if (!canvas || !parent || !ctx) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      w = parent.clientWidth;
      h = parent.clientHeight;
      canvas.width = Math.max(1, Math.floor(w * dpr));
      canvas.height = Math.max(1, Math.floor(h * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      draw();
    }

    function draw() {
      if (!ctx) return;
      ctx.clearRect(0, 0, w, h);
      const cols = Math.ceil(w / gap) + 1;
      const rows = Math.ceil(h / gap) + 1;
      for (let r = 0; r < rows; r++) {
        for (let c = 0; c < cols; c++) {
          const x = c * gap + gap * 0.5;
          const y = r * gap + gap * 0.5;
          const dx = x - mouse.x;
          const dy = y - mouse.y;
          const dist = Math.hypot(dx, dy);
          const t = Math.max(0, 1 - dist / proximity);

          // Fade naturally toward bottom and right edges so hero breathes cleanly
          const edgeFade = Math.max(0, 1 - y / (h * 0.96));
          if (edgeFade <= 0.04) continue;

          if (t > 0.01) {
            const ox = (dx / Math.max(dist, 1)) * t * -2.2;
            const oy = (dy / Math.max(dist, 1)) * t * -2.2;
            ctx.beginPath();
            ctx.arc(x + ox, y + oy, radius + t * 1.15, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(194, 65, 12, ${(0.12 + t * 0.42) * edgeFade})`;
            ctx.fill();
          } else {
            ctx.beginPath();
            ctx.arc(x, y, radius, 0, Math.PI * 2);
            ctx.fillStyle = `rgba(22, 21, 19, ${0.095 * edgeFade})`;
            ctx.fill();
          }
        }
      }
    }

    function onMove(e: MouseEvent) {
      const rect = canvas?.getBoundingClientRect();
      if (!rect) return;
      mouse.x = e.clientX - rect.left;
      mouse.y = e.clientY - rect.top;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(draw);
    }

    function onLeave() {
      mouse.x = -9999;
      mouse.y = -9999;
      cancelAnimationFrame(raf);
      raf = requestAnimationFrame(draw);
    }

    const parent = canvas.parentElement;
    resize();
    window.addEventListener("resize", resize);
    parent?.addEventListener("mousemove", onMove);
    parent?.addEventListener("mouseleave", onLeave);
    return () => {
      cancelAnimationFrame(raf);
      window.removeEventListener("resize", resize);
      parent?.removeEventListener("mousemove", onMove);
      parent?.removeEventListener("mouseleave", onLeave);
    };
  }, [gap, radius, proximity]);

  return <canvas ref={canvasRef} className="paper-dot-grid" aria-hidden="true" />;
}
