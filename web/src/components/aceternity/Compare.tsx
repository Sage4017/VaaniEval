import React, { useRef, useState } from "react";
import { AnimatePresence, motion } from "framer-motion";
import { MoveHorizontal } from "lucide-react";

/**
 * Interactive 3-Arm Transcript Compare inspired by Aceternity Compare + PaceUI Tabs.
 * Default "Side-by-side" view keeps both Devanagari and Hinglish transcripts
 * 100% legible and unclipped, while "Wipe" mode activates the draggable
 * before/after comparison slider across Arm A and Arm C.
 */
export function TranscriptCompare({
  refText,
  armALabel,
  armAText,
  armAWer,
  armBLabel,
  armBText,
  armBWer,
  armCLabel,
  armCText,
  armCWer,
}: {
  refText: string;
  armALabel: string;
  armAText: string;
  armAWer: number;
  armBLabel?: string;
  armBText?: string;
  armBWer?: number;
  armCLabel: string;
  armCText: string;
  armCWer: number;
}) {
  const [mode, setMode] = useState<"diff" | "wipe">("diff");
  const [activeArm, setActiveArm] = useState<"A" | "B" | "C">("C");
  const [pct, setPct] = useState(50);
  const [dragging, setDragging] = useState(false);
  const stageRef = useRef<HTMLDivElement>(null);

  function updateFromClientX(clientX: number) {
    const el = stageRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    const raw = ((clientX - rect.left) / Math.max(rect.width, 1)) * 100;
    setPct(Math.max(4, Math.min(96, raw)));
  }

  const hasB = Boolean(armBLabel && armBText && typeof armBWer === "number");
  const current =
    activeArm === "A"
      ? { label: armALabel, text: armAText, wer: armAWer, tone: "bad" as const }
      : activeArm === "B" && hasB
      ? { label: armBLabel!, text: armBText!, wer: armBWer!, tone: "warn" as const }
      : { label: armCLabel, text: armCText, wer: armCWer, tone: "ok" as const };

  return (
    <div className="compare-wrap">
      <div className="compare-meta">
        <span>Reference</span>
        <div className="compare-mode-switch" role="tablist" aria-label="Comparison view">
          <button
            type="button"
            className={`compare-mode-btn ${mode === "diff" ? "active" : ""}`}
            onClick={() => setMode("diff")}
          >
            Stacked
          </button>
          <button
            type="button"
            className={`compare-mode-btn ${mode === "wipe" ? "active" : ""}`}
            onClick={() => setMode("wipe")}
          >
            Wipe slider
          </button>
        </div>
      </div>

      <p className="quote-ref" style={{ marginBottom: 14 }}>
        &ldquo;{refText}&rdquo;
      </p>

      {mode === "diff" ? (
        <div className="compare-card">
          <div className="compare-row bad">
            <span className="tag bad">Arm A</span>
            <span className="compare-row-text">{armAText}</span>
            <span className="mono compare-wer bad">{(armAWer * 100).toFixed(0)}%</span>
          </div>

          <div className="compare-switcher-row">
            <span className="mono compare-switch-label">Compare against:</span>
            <div className="compare-arm-pills">
              {(["A", ...(hasB ? ["B"] : []), "C"] as ("A" | "B" | "C")[]).map((k) => (
                <button
                  key={k}
                  type="button"
                  className={`compare-arm-pill ${activeArm === k ? "active" : ""}`}
                  onClick={() => setActiveArm(k)}
                >
                  {activeArm === k && (
                    <motion.span
                      layoutId="compare-arm-active"
                      className="compare-arm-bg"
                      transition={{ type: "spring", stiffness: 460, damping: 36 }}
                    />
                  )}
                  <span style={{ position: "relative", zIndex: 1 }}>Arm {k}</span>
                </button>
              ))}
            </div>
          </div>

          <AnimatePresence mode="wait">
            <motion.div
              key={activeArm}
              initial={{ opacity: 0, y: 4 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -4 }}
              transition={{ duration: 0.16 }}
              className={`compare-row ${current.tone}`}
              style={{ borderBottom: "none" }}
            >
              <span className={`tag ${current.tone}`}>{current.label}</span>
              <span className="compare-row-text">{current.text}</span>
              <span className={`mono compare-wer ${current.tone}`}>{(current.wer * 100).toFixed(0)}%</span>
            </motion.div>
          </AnimatePresence>
        </div>
      ) : (
        <div
          ref={stageRef}
          className={`compare-stage ${dragging ? "dragging" : ""}`}
          onPointerDown={(e) => {
            setDragging(true);
            e.currentTarget.setPointerCapture(e.pointerId);
            updateFromClientX(e.clientX);
          }}
          onPointerMove={(e) => {
            if (dragging) updateFromClientX(e.clientX);
          }}
          onPointerUp={() => setDragging(false)}
          onPointerCancel={() => setDragging(false)}
          role="slider"
          aria-label="Drag to wipe between Arm A and Arm C transcripts"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(pct)}
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "ArrowLeft") setPct((p) => Math.max(4, p - 6));
            if (e.key === "ArrowRight") setPct((p) => Math.min(96, p + 6));
          }}
        >
          <div className="compare-layer compare-good">
            <div className="compare-badge-row">
              <span className="tag ok">{armCLabel}</span>
              <span className="mono compare-wer ok">{(armCWer * 100).toFixed(0)}% WER</span>
            </div>
            <div className="compare-text">{armCText}</div>
          </div>

          <div
            className="compare-layer compare-bad"
            style={{ clipPath: `inset(0 ${100 - pct}% 0 0)` }}
            aria-hidden="true"
          >
            <div className="compare-badge-row">
              <span className="tag bad">{armALabel}</span>
              <span className="mono compare-wer bad">{(armAWer * 100).toFixed(0)}% WER</span>
            </div>
            <div className="compare-text">{armAText}</div>
          </div>

          <div className="compare-divider" style={{ left: `${pct}%` }}>
            <span className="compare-handle">
              <MoveHorizontal size={12} />
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
