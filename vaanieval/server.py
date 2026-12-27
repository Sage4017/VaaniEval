"""FastAPI server for VaaniEval Live Local Mode (safe uploads, zero key leakage)."""

from __future__ import annotations

import os
import tempfile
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
MAX_UPLOAD_BYTES = 5 * 1024 * 1024

app = FastAPI(title="VaaniEval Local API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", "http://127.0.0.1:8080", "http://localhost:8080"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def _get_guard() -> VaaniGuard:
    return VaaniGuard.from_bundle(Path("models"))


@app.get("/api/health")
def health() -> dict:
    cache = APICache()
    stats = cache.stats()
    cache.close()
    return {
        "mode": "live",
        "sarvam_configured": SarvamClient().configured,
        "model_bundle_present": Path("models/failure_predictor.joblib").exists(),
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
    ext = Path(file.filename or "clip.wav").suffix.lower() or ".wav"
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio type: {ext}")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds 5 MB limit.")

    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        y, sr = load_audio_mono_16k(tmp_path)
        if len(y) / sr > 30.0:
            raise HTTPException(status_code=400, detail="Audio exceeds 30s live-check limit.")
        guard = _get_guard()
        decision = guard.check_waveform(y, sr, text=text, prev_turn=prev_turn, language=language, cost_fn=cost_fn, cost_fp=cost_fp)
        spec = analyze_spectral(y, sr)
        pros = extract_prosody_features(y, sr, text=text, prev_turn_text=prev_turn)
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
    ext = Path(file.filename or "clip.wav").suffix.lower() or ".wav"
    if ext not in ALLOWED_EXTS:
        raise HTTPException(status_code=400, detail=f"Unsupported audio type: {ext}")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Audio file exceeds 5 MB limit.")
    cache = APICache()
    client = SarvamClient(cache=cache)
    if not client.configured:
        cache.close()
        raise HTTPException(status_code=503, detail="SARVAM_API_KEY not configured in local .env.")
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(raw)
        tmp_path = tmp.name
    try:
        kt_list = [k.strip() for k in keyterms.split(",") if k.strip()][:50]
        res = client.speech_to_text(tmp_path, language_code=language, mode=mode, keyterms=kt_list)
        return res.model_dump()
    finally:
        cache.close()
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.get("/api/demo/{name}")
def get_demo_json(name: str) -> FileResponse:
    safe = Path(name).name
    target = Path("web/public/demo") / safe
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail="Demo artifact not found.")
    return FileResponse(str(target))


if Path("web/dist").exists():
    app.mount("/", StaticFiles(directory="web/dist", html=True), name="static")
