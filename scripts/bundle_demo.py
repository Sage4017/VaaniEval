"""Bundle real CC-BY-4.0 audio, spectrograms, JSONs, and latency benchmark into web/public/demo/."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from vaanieval.guard import VaaniGuard, benchmark_guard_latency
from vaanieval.spectral import load_audio_mono_16k


def _to_mp3(src: Path, dst: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.copy2(src, dst)
        return True
    proc = subprocess.run(
        [ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", "16000", "-b:a", "48k", str(dst)],
        capture_output=True,
        timeout=20,
    )
    return proc.returncode == 0 and dst.exists()


def main() -> None:
    demo = Path("web/public/demo")
    audio_dir = demo / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)
    # Clean old audio files so bundle stays tight
    for old in list(audio_dir.glob("*.wav")) + list(audio_dir.glob("*.mp3")):
        old.unlink()

    run = json.loads(Path("runs/baseline.json").read_text(encoding="utf-8"))
    top_set = set(run["top_triage_ids"])
    copied = 0
    first_wav: Path | None = None
    guard = VaaniGuard.from_bundle("models")
    for r in run["results"]:
        src = r["clip"].get("audio_path")
        if not src or not Path(src).exists():
            continue
        if first_wav is None:
            first_wav = Path(src)
        is_q = r["clip"].get("is_question") is True
        if copied < 18 and (r["clip"]["id"] in top_set or is_q or copied < 8):
            dst = audio_dir / f"{r['clip']['id']}.mp3"
            if _to_mp3(Path(src), dst):
                r["audio_public_url"] = f"/demo/audio/{dst.name}"
                copied += 1
        png = demo / "spectrograms" / f"{r['clip']['id']}.png"
        if png.exists():
            r["spectrogram_file"] = png.name
        if r.get("spectral"):
            from vaanieval.schemas import ProsodyFeatures, SpectralFeatures
            spec_obj = SpectralFeatures(**r["spectral"])
            pros_obj = ProsodyFeatures(**r["prosody"]) if r.get("prosody") else ProsodyFeatures(
                speaker_median_f0_hz=0.0, f0_terminal_slope_st_s=0.0, f0_end_to_median_st=0.0, tail_energy_slope_db_s=0.0, voicing_confidence=0.0
            )
            dec = guard._decide_from_features(spec_obj, pros_obj, text=(r.get("transcription") or {}).get("text", ""), language=r["clip"].get("language", "hi-IN"))
            r["guard_risk"] = dec.risk_score
            r["guard_action"] = dec.action.value

    # Also ensure every existing spectrogram PNG is referenced cleanly
    (demo / "run.json").write_text(json.dumps(run, indent=2, ensure_ascii=False), encoding="utf-8")
    shutil.copy2(Path("runs/calibration.json"), demo / "calibration.json")
    shutil.copy2(Path("runs/keyterms.json"), demo / "keyterms.json")
    shutil.copy2(Path("models/model_card.json"), demo / "model_card.json")

    sample_wav = first_wav or next(audio_dir.glob("*.mp3"))
    y, sr = load_audio_mono_16k(sample_wav)
    guard = VaaniGuard.from_bundle("models")
    bench = benchmark_guard_latency(guard, y, sr, runs=40)
    (demo / "guard_bench.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")

    total_mb = sum(p.stat().st_size for p in demo.rglob("*") if p.is_file()) / 1e6
    print(f"Bundled {copied} real MP3s | total demo size: {total_mb:.2f} MB")
    print("VaaniGuard latency:", bench)
    print("Summary:", json.dumps(run["summary"], indent=2))
    mc = json.loads((demo / "model_card.json").read_text(encoding="utf-8"))
    print("ML metrics:", json.dumps(mc.get("metrics"), indent=2))
    pa = mc.get("prosody_ablation", {})
    if pa.get("available"):
        print("Prosody '?' vs '.' ablation:", json.dumps(
            {k: {"auc": v["auc"], "ci": [v["ci_low"], v["ci_high"]]} for k, v in pa["models"].items()},
            indent=2,
        ))


if __name__ == "__main__":
    main()
