"""Generate real bulbul:v4-flash VaaniGuard regional prompts + Fourier TTS acoustic audit."""

from __future__ import annotations

import base64
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

from vaanieval.adapters.sarvam import SarvamClient
from vaanieval.cache import APICache
from vaanieval.guard import REGIONAL_PROMPTS
from vaanieval.spectral import analyze_spectral, load_audio_mono_16k

TARGETS = [
    ("hi-IN", "RETRY", "hi_retry", "hi-IN", "anushka", REGIONAL_PROMPTS["hi-IN"]["RETRY"]),
    ("hi-IN", "CONFIRM", "hi_confirm", "hi-IN", "anushka", REGIONAL_PROMPTS["hi-IN"]["CONFIRM"]),
    ("mr-IN", "RETRY", "mr_retry", "mr-IN", "anushka", REGIONAL_PROMPTS["mr-IN"]["RETRY"]),
    ("en-IN", "RETRY", "en_retry", "en-IN", "anushka", REGIONAL_PROMPTS["en-IN"]["RETRY"]),
]


def _wav_to_mp3(src: Path, dst: Path) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        shutil.copy2(src, dst)
        return True
    p = subprocess.run(
        [ffmpeg, "-y", "-i", str(src), "-ac", "1", "-ar", "16000", "-b:a", "48k", str(dst)],
        capture_output=True,
        timeout=20,
    )
    return p.returncode == 0 and dst.exists()


def main() -> None:
    out_dir = Path("web/public/demo/prompts")
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = APICache()
    client = SarvamClient(cache=cache)
    if not client.configured:
        raise SystemExit("SARVAM_API_KEY not configured in .env")

    audit = []
    for lang_label, action, slug, lang_code, speaker, text in TARGETS:
        # Try bulbul:v4-flash first, gracefully fall back to bulbul:v3 if speaker/model rejects
        resp = client.text_to_speech(text, target_language_code=lang_code, speaker=speaker, model="bulbul:v4-flash")
        used_model = "bulbul:v4-flash"
        if "error" in resp:
            print(f"[warn] {slug} v4-flash err: {resp}; trying bulbul:v3...")
            resp = client.text_to_speech(text, target_language_code=lang_code, speaker="shubh", model="bulbul:v3")
            used_model = "bulbul:v3"
        if "error" in resp or not resp.get("audios"):
            print(f"[err] {slug} failed: {resp}")
            continue

        wav_bytes = base64.b64decode(resp["audios"][0])
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(wav_bytes)
            tmp_wav = Path(tmp.name)
        try:
            y, sr = load_audio_mono_16k(tmp_wav)
            spec = analyze_spectral(y, sr)
            mp3_path = out_dir / f"{slug}.mp3"
            _wav_to_mp3(tmp_wav, mp3_path)
            entry = {
                "slug": slug,
                "language": lang_label,
                "action": action,
                "model": used_model,
                "text": text,
                "audio_url": f"/demo/prompts/{mp3_path.name}",
                "spectral": spec.model_dump(),
            }
            audit.append(entry)
            print(
                f"OK {slug} ({used_model}) | dur={spec.duration_s}s | "
                f"SNR={spec.snr_est_db} dB | >3.4kHz={spec.high_freq_ratio*100:.2f}% | hum_z={spec.hum_50hz_zscore}"
            )
        finally:
            tmp_wav.unlink(missing_ok=True)

    (Path("runs/tts_audit.json")).write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    (Path("web/public/demo/tts_audit.json")).write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(audit)} audited TTS prompts -> web/public/demo/tts_audit.json")
    cache.close()


if __name__ == "__main__":
    main()
