"""FastAPI server for VaaniEval Live Local Mode (safe uploads, zero key leakage)."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from vaanieval.adapters.sarvam import SarvamClient
from vaanieval.cache import APICache
from vaanieval.guard import VaaniGuard
from vaanieval.prosody import extract_prosody_features
from vaanieval.spectral import analyze_spectral, extract_psd_curve, load_audio_mono_16k

ALLOWED_EXTS = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac"}
ALLOWED_MEDIA_EXTS = ALLOWED_EXTS | {".png", ".webp"}
ALLOWED_STT_MODES = {"transcribe", "translate", "verbatim", "translit", "codemix"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024
UPLOAD_CHUNK_BYTES = 64 * 1024
RUNS_DIR = Path("runs")
DEMO_DIR = Path("web/public/demo")
MODELS_DIR = Path("models")

_GUARD_CACHE: dict[str, object] = {"mtime": None, "guard": None}


async def _read_upload_bounded(
    file: UploadFile,
    max_bytes: int = MAX_UPLOAD_BYTES,
    chunk_size: int = UPLOAD_CHUNK_BYTES,
) -> bytes:
    """Read an UploadFile in bounded chunks, rejecting oversized bodies before buffering them."""
    buf = bytearray()
    total = 0
    while True:
        remaining = max_bytes - total
        to_read = min(chunk_size, remaining + 1)
        chunk = await file.read(to_read)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            limit_mb = max_bytes / (1024 * 1024)
            raise HTTPException(
                status_code=413,
                detail=f"Audio file exceeds {limit_mb:g} MB limit.",
            )
        buf.extend(chunk)
    return bytes(buf)


def _safe_resolve_under(base: Path, name: str) -> Optional[Path]:
    """Return resolved path strictly inside base, preventing path traversal."""
    if not name or "\x00" in name or "/" in name or "\\" in name or ".." in name or name in (".",):
        return None
    root = base.resolve()
    target = (root / name).resolve()
    try:
        target.relative_to(root)
    except ValueError:
        return None
    if target == root:
        return None
    return target


app = FastAPI(title="VaaniEval Local API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://127.0.0.1:8080", "http://localhost:8080"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _get_guard() -> VaaniGuard:
    """Load VaaniGuard once and reload automatically only if the model bundle changes on disk."""
    json_file = MODELS_DIR / "model_weights.json"
    model_file = json_file if json_file.exists() else (MODELS_DIR / "failure_predictor.joblib")
    mtime = model_file.stat().st_mtime if model_file.exists() else -1.0
    if _GUARD_CACHE["guard"] is None or _GUARD_CACHE["mtime"] != mtime:
        _GUARD_CACHE["guard"] = VaaniGuard.from_bundle(MODELS_DIR)
        _GUARD_CACHE["mtime"] = mtime
    return _GUARD_CACHE["guard"]  # type: ignore[return-value]


@app.get("/api/health")
def health() -> dict:
    with APICache() as cache:
        stats = cache.stats()
    return {
        "mode": "live",
        "sarvam_configured": SarvamClient().configured,
        "model_bundle_present": (MODELS_DIR / "failure_predictor.joblib").exists(),
        "cache": stats,
    }


@app.post("/api/predict")
async def predict_upload(
    file: UploadFile = File(...),
    text: str = Form(""),
    prev_turn: str = Form(""),
    language: str = Form("hi-IN"),
    cost_fn: float = Form(5.0),
    cost_fp: float = Form(1.0),
) -> dict:
    if not (math.isfinite(cost_fn) and math.isfinite(cost_fp) and cost_fn > 0 and cost_fp > 0):
        raise HTTPException(status_code=400, detail="cost_fn and cost_fp must be finite positive numbers.")
    ext = Path(file.filename or "clip.wav").suffix.lower() or ".wav"
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio type: {ext}")
    raw = await _read_upload_bounded(file, max_bytes=MAX_UPLOAD_BYTES)
    if not raw:
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        try:
            y, sr = load_audio_mono_16k(tmp_path)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Could not decode audio: {exc}")
        if len(y) == 0:
            raise HTTPException(status_code=400, detail="Decoded audio has zero samples.")
        if len(y) / sr > 30.0:
            raise HTTPException(status_code=400, detail="Audio exceeds 30s live-check limit.")
        guard = _get_guard()
        t0 = time.perf_counter()
        spec = analyze_spectral(y, sr)
        pros = extract_prosody_features(y, sr, text=text, prev_turn_text=prev_turn, tail_seconds=1.0)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        decision = guard._decide_from_features(
            spec,
            pros,
            text=text,
            language=language,
            cost_fn=cost_fn,
            cost_fp=cost_fp,
            elapsed_ms=elapsed_ms,
        )
        psd_f, psd_db = extract_psd_curve(y, sr, n_points=64)
        return {
            "decision": decision.model_dump(),
            "spectral": spec.model_dump(),
            "prosody": pros.model_dump(),
            "psd_freqs_hz": psd_f,
            "psd_db": psd_db,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/api/transcribe")
async def transcribe_upload(
    file: UploadFile = File(...),
    language: str = Form("hi-IN"),
    mode: str = Form("transcribe"),
    keyterms: str = Form(""),
) -> dict:
    if mode not in ALLOWED_STT_MODES:
        raise HTTPException(status_code=400, detail=f"Unsupported mode: {mode}. Allowed: {sorted(ALLOWED_STT_MODES)}")
    ext = Path(file.filename or "clip.wav").suffix.lower() or ".wav"
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio type: {ext}")
    raw = await _read_upload_bounded(file, max_bytes=MAX_UPLOAD_BYTES)
    if not raw:
        raise HTTPException(status_code=400, detail="Audio file is empty.")
    with APICache() as cache:
        client = SarvamClient(cache=cache)
        if not client.configured:
            raise HTTPException(status_code=503, detail="SARVAM_API_KEY not configured in local .env.")
        with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
            tmp.write(raw)
            tmp_path = tmp.name
        try:
            kt_list = [k.strip() for k in keyterms.split(",") if k.strip()][:50]
            res = client.speech_to_text(tmp_path, language_code=language, mode=mode, keyterms=kt_list)
            return res.model_dump()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)


@app.get("/api/runs")
def list_runs() -> dict:
    items = []
    if RUNS_DIR.exists():
        for p in sorted(RUNS_DIR.glob("*.json")):
            entry: dict = {"id": p.stem, "filename": p.name, "size_bytes": p.stat().st_size, "is_eval_run": False}
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(data, dict) and isinstance(data.get("summary"), dict) and isinstance(data.get("results"), list):
                    entry["is_eval_run"] = True
                    entry["n"] = data["summary"].get("n")
                    entry["has_live_asr"] = data["summary"].get("has_live_asr")
            except Exception:
                pass
            items.append(entry)
    return {"runs": items}


@app.get("/api/runs/{run_id}")
def get_run(run_id: str) -> FileResponse:
    safe_id = run_id[:-5] if run_id.endswith(".json") else run_id
    target = _safe_resolve_under(RUNS_DIR, f"{safe_id}.json")
    if target is None or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Run not found.")
    return FileResponse(str(target), media_type="application/json")


@app.get("/api/audio/{run_id}/{filename}")
def get_audio_or_media(run_id: str, filename: str) -> FileResponse:
    run_subdir = _safe_resolve_under(RUNS_DIR, run_id)
    if run_subdir is None:
        raise HTTPException(status_code=400, detail="Invalid run_id.")
    if Path(filename).suffix.lower() not in ALLOWED_MEDIA_EXTS:
        raise HTTPException(status_code=400, detail="Unsupported media extension.")
    candidates = [
        run_subdir,
        DEMO_DIR / "audio",
        DEMO_DIR / "prompts",
        DEMO_DIR / "spectrograms",
    ]
    for base in candidates:
        target = _safe_resolve_under(base, filename)
        if target is not None and target.exists() and target.is_file():
            return FileResponse(str(target))
    raise HTTPException(status_code=404, detail="Audio or spectrogram artifact not found.")


@app.get("/api/demo/{name}")
def get_demo_json(name: str) -> FileResponse:
    target = _safe_resolve_under(DEMO_DIR, name)
    if target is None or not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Demo artifact not found.")
    return FileResponse(str(target))


if Path("web/dist").exists():
    app.mount("/", StaticFiles(directory="web/dist", html=True), name="static")
