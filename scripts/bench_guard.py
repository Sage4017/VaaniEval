"""Repeatable CPU latency benchmark for VaaniGuard.

Reports sample count, hardware/platform details, warm-up count, and p50/p95/max latency
so performance claims can be reproduced independently of functional unit tests.

Usage:
    python scripts/bench_guard.py --runs 40 --warmup 5 --duration-s 2.0
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from vaanieval.guard import VaaniGuard


def _make_test_waveform(duration_s: float = 2.0, sr: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, duration_s, int(duration_s * sr), endpoint=False)
    # Voiced harmonic speech-like signal (no network or external audio required)
    y = 0.25 * np.sin(2.0 * np.pi * 180.0 * t) + 0.12 * np.sin(2.0 * np.pi * 360.0 * t)
    return y.astype(np.float32)


def run_benchmark(
    runs: int = 40,
    warmup: int = 5,
    duration_s: float = 2.0,
    bundle: str = "models",
    audio_path: str = "",
) -> dict:
    sr = 16000
    if audio_path and Path(audio_path).exists():
        from vaanieval.spectral import load_audio_mono_16k

        y, sr = load_audio_mono_16k(audio_path)
        source = str(audio_path)
    else:
        y = _make_test_waveform(duration_s=duration_s, sr=sr)
        source = f"synthetic_harmonic_{duration_s}s"

    guard = VaaniGuard.from_bundle(bundle) if Path(bundle).exists() else VaaniGuard()

    for _ in range(max(0, warmup)):
        guard.check_waveform(y, sr, text="refund approved", prev_turn="Your refund was processed.")

    timings_ms: list[float] = []
    for _ in range(runs):
        t0 = time.perf_counter()
        guard.check_waveform(y, sr, text="refund approved", prev_turn="Your refund was processed.")
        timings_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.asarray(timings_ms, dtype=float)
    return {
        "benchmark": "VaaniGuard.check_waveform",
        "source": source,
        "duration_s": round(float(len(y) / sr), 3),
        "sample_rate": int(sr),
        "bundle_loaded": guard.model is not None,
        "warmup_runs": int(warmup),
        "runs": int(runs),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "min_ms": round(float(np.min(arr)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "environment": {
            "python": platform.python_version(),
            "os": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "note": (
            "Measured end-to-end wall time of VaaniGuard.check_waveform (Fourier + F0 + decision) on CPU. "
            "Parallel execution with STT hides this latency only when STT latency exceeds guard latency."
        ),
    }


def main() -> None:
    p = argparse.ArgumentParser(description="Repeatable VaaniGuard CPU latency benchmark.")
    p.add_argument("--runs", type=int, default=40)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--duration-s", type=float, default=2.0)
    p.add_argument("--bundle", default="models")
    p.add_argument("--audio", default="")
    p.add_argument("--out", default="")
    args = p.parse_args()

    report = run_benchmark(
        runs=args.runs,
        warmup=args.warmup,
        duration_s=args.duration_s,
        bundle=args.bundle,
        audio_path=args.audio,
    )
    text = json.dumps(report, indent=2)
    print(text)
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
