"""Zero-bloat Hugging Face Datasets Server loader (pure httpx + ffmpeg).

Pulls real, ungated CC-BY-4.0 slices — ZERO synthetic noise generation:
1. sarvamai/indic-diarbench (Hindi & Marathi): real timestamps, speaker_id (prev_turn!),
   real '?' vs '.' punctuation, inline English loanwords 'word(english)'.
2. dianavdavidson/MUCS-Hinglish: 16 kHz code-mixed audio, exact speaker_id,
   ratio_english_words, exact english_words keyterms.
3. data/custom/: optional user/friend real minimal-pair recordings.
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path
from typing import Optional

import httpx

from vaanieval.schemas import ClipRecord

HF_ROWS_URL = "https://datasets-server.huggingface.co/rows"
_GLOSS_WORD_RE = re.compile(r"\(([A-Za-z][A-Za-z0-9\s\-]{1,28})\)")


def _download_file(url: str, dest: Path, timeout_s: float = 45.0) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1000:
        return dest
    with httpx.Client(timeout=timeout_s, follow_redirects=True) as client:
        with client.stream("GET", url, headers={"User-Agent": "vaanieval/1.0"}) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes(65536):
                    f.write(chunk)
    return dest


def _slice_wav_ffmpeg(src: Path, dest: Path, start_s: float, end_s: float, target_sr: int = 16000) -> bool:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    dur = max(0.3, min(end_s - start_s, 15.0))
    dest.parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.run(
        [
            ffmpeg, "-y",
            "-ss", f"{max(0.0, start_s):.3f}",
            "-t", f"{dur:.3f}",
            "-i", str(src),
            "-ac", "1", "-ar", str(target_sr), "-c:a", "pcm_s16le",
            str(dest),
        ],
        capture_output=True,
        timeout=30,
    )
    return proc.returncode == 0 and dest.exists() and dest.stat().st_size > 800


def fetch_indic_diarbench_slice(
    out_dir: str | Path = "data/public/indic_diarbench",
    languages: tuple[str, ...] = ("Hindi", "Marathi"),
    max_recordings_per_lang: int = 2,
    max_questions_per_lang: int = 14,
    max_statements_per_lang: int = 18,
) -> list[ClipRecord]:
    """Pull real multi-speaker turns (balanced '?' vs '.') with prev_turn context from Indic-DiarBench."""
    out = Path(out_dir)
    raw_dir = out / "raw"
    clips_dir = out / "clips"
    records: list[ClipRecord] = []

    for lang in languages:
        lang_code = "hi-IN" if lang == "Hindi" else "mr-IN"
        rows = []
        for offset in (0, 15):
            try:
                with httpx.Client(timeout=25.0) as client:
                    resp = client.get(
                        HF_ROWS_URL,
                        params={"dataset": "sarvamai/indic-diarbench", "config": lang, "split": "test", "offset": offset, "length": 15},
                        headers={"User-Agent": "vaanieval/1.0"},
                    )
                    if resp.status_code != 200:
                        break
                    batch = resp.json().get("rows", [])
                    if not batch:
                        break
                    rows.extend(batch)
            except Exception as exc:
                print(f"[warn] Indic-DiarBench {lang} offset={offset} fetch failed: {exc}")
                break

        if not rows:
            continue

        # Rank recordings by count of valid '?' turns so Hindi & Marathi '?' stay balanced!
        def _q_score(rw: dict) -> int:
            segs = (rw.get("row") or {}).get("annotated_transcript") or []
            return sum(
                1 for s in segs
                if "?" in str(s.get("transcript", "")) and 1.6 <= float(s.get("end_time", 0)) - float(s.get("start_time", 0)) <= 12.0
            )

        ranked_rows = sorted(rows, key=_q_score, reverse=True)
        seen_recs: set[str] = set()
        picked_rows = []
        for rw in ranked_rows:
            row = rw.get("row", {})
            rec_id = str(row.get("recording_id", ""))
            if not rec_id or rec_id in seen_recs:
                continue
            seen_recs.add(rec_id)
            picked_rows.append(row)
            if len(picked_rows) >= max_recordings_per_lang:
                break
        if len(picked_rows) < max_recordings_per_lang:
            for rw in ranked_rows:
                row = rw.get("row", {})
                if row not in picked_rows:
                    picked_rows.append(row)
                if len(picked_rows) >= max_recordings_per_lang:
                    break

        q_count = 0
        s_count = 0
        for row in picked_rows:
            audio_info = row.get("audio") or []
            if not audio_info or not isinstance(audio_info, list):
                continue
            src_url = audio_info[0].get("src")
            sample_id = str(row.get("sample_id") or row.get("recording_id") or "sample")
            if not src_url:
                continue
            raw_path = raw_dir / f"{sample_id}.wav"
            try:
                _download_file(src_url, raw_path, timeout_s=60.0)
            except Exception as exc:
                print(f"[warn] Audio download failed for {sample_id}: {exc}")
                continue

            segs = row.get("annotated_transcript") or []
            rec_id = str(row.get("recording_id", sample_id))
            dtype = str(row.get("dataset_type", "real"))
            for idx, seg in enumerate(segs):
                txt = str(seg.get("transcript", "")).strip()
                t0 = float(seg.get("start_time", 0.0))
                t1 = float(seg.get("end_time", 0.0))
                dur = t1 - t0
                if not (1.6 <= dur <= 12.0) or len(txt.split()) < 3:
                    continue
                is_q = "?" in txt
                if is_q and q_count >= max_questions_per_lang:
                    continue
                if (not is_q) and s_count >= max_statements_per_lang:
                    continue

                prev_txt = str(segs[idx - 1].get("transcript", "")).strip() if idx > 0 else ""
                prev_spk = str(segs[idx - 1].get("speaker_id", "")) if idx > 0 else None
                clip_id = f"diar_{lang.lower()[:2]}_{sample_id}_{idx:03d}"
                wav_path = clips_dir / f"{clip_id}.wav"
                if not wav_path.exists():
                    ok = _slice_wav_ffmpeg(raw_path, wav_path, t0, t1, target_sr=16000)
                    if not ok:
                        continue

                loanwords = list(dict.fromkeys(m.strip() for m in _GLOSS_WORD_RE.findall(txt)))
                records.append(
                    ClipRecord(
                        id=clip_id,
                        source_dataset="sarvamai/indic-diarbench",
                        group_id=f"{rec_id}:{seg.get('speaker_id', 'SPK')}",
                        audio_path=wav_path.as_posix(),
                        language=lang_code,
                        cohort_tag=f"{lang.lower()}_{'question' if is_q else 'statement'}",
                        reference_text=txt,
                        prev_turn_text=prev_txt,
                        prev_speaker_id=prev_spk,
                        speaker_id=str(seg.get("speaker_id", "")),
                        is_question=is_q,
                        english_words=loanwords,
                        keyterms=loanwords[:12],
                        dataset_type=dtype,
                        start_time=round(t0, 3),
                        end_time=round(t1, 3),
                    )
                )
                if is_q:
                    q_count += 1
                else:
                    s_count += 1
    return records


def fetch_mucs_hinglish_slice(
    out_dir: str | Path = "data/public/mucs_hinglish",
    max_clips: int = 20,
) -> list[ClipRecord]:
    """Pull real code-switched Hinglish segments (speaker_id + english_words keyterms!) from MUCS-Hinglish."""
    out = Path(out_dir)
    clips_dir = out / "clips"
    records: list[ClipRecord] = []
    try:
        with httpx.Client(timeout=25.0) as client:
            resp = client.get(
                HF_ROWS_URL,
                params={"dataset": "dianavdavidson/MUCS-Hinglish", "config": "default", "split": "test", "offset": 0, "length": max_clips * 3},
                headers={"User-Agent": "vaanieval/1.0"},
            )
            resp.raise_for_status()
            rows = resp.json().get("rows", [])
    except Exception as exc:
        print(f"[warn] MUCS-Hinglish fetch failed: {exc}")
        return records

    for rw in rows:
        if len(records) >= max_clips:
            break
        row = rw.get("row", {})
        audio_info = row.get("audio") or []
        if not audio_info:
            continue
        src_url = audio_info[0].get("src")
        seg_id = str(row.get("segment_id", f"mucs_{len(records):03d}"))
        txt = str(row.get("transcript", "")).strip()
        if not src_url or len(txt.split()) < 4:
            continue
        wav_path = clips_dir / f"{seg_id}.wav"
        try:
            _download_file(src_url, wav_path, timeout_s=45.0)
        except Exception as exc:
            print(f"[warn] MUCS clip {seg_id} download failed: {exc}")
            continue
        eng_raw = str(row.get("english_words", "")).strip()
        eng_words = [w for w in eng_raw.split() if len(w) > 1]
        records.append(
            ClipRecord(
                id=f"mucs_{seg_id}",
                source_dataset="dianavdavidson/MUCS-Hinglish",
                group_id=f"mucs:{row.get('speaker_id', 'spk')}",
                audio_path=str(wav_path),
                language="hi-IN",
                cohort_tag="hinglish_codemix",
                reference_text=txt,
                speaker_id=str(row.get("speaker_id", "")),
                is_question=None,  # MUCS strips '?' punctuation — do NOT mislabel as False!
                code_mix_ratio=round(float(row.get("ratio_english_words", 0.0)), 3),
                english_words=eng_words,
                keyterms=eng_words[:12],
                dataset_type="code_mixed_lecture",
            )
        )
    return records


def load_custom_clips(custom_dir: str | Path = "data/custom") -> list[ClipRecord]:
    """Load real custom/phone audio clips from data/custom/.

    Supports:
    - Optional metadata.jsonl with fields {file|audio_path, reference_text, language, prev_turn_text, speaker_id, is_question, cohort_tag}
    - Or bare .wav/.mp3/.m4a/.webm/.ogg/.flac files with optional matching <stem>.txt reference sidecars.
    """
    base = Path(custom_dir)
    if not base.exists():
        return []

    audio_exts = {".wav", ".mp3", ".m4a", ".webm", ".ogg", ".flac"}
    records: list[ClipRecord] = []
    seen: set[str] = set()

    meta_file = base / "metadata.jsonl"
    if meta_file.exists():
        for idx, raw_line in enumerate(meta_file.read_text(encoding="utf-8").splitlines()):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            rel = item.get("file") or item.get("audio_path") or ""
            ap = (base / rel) if rel and not Path(rel).is_absolute() else Path(rel)
            if not ap.exists() or ap.suffix.lower() not in audio_exts:
                continue
            cid = str(item.get("id") or f"custom_{ap.stem}")
            seen.add(ap.resolve().as_posix())
            ref = str(item.get("reference_text", "")).strip()
            is_q = item.get("is_question")
            if is_q is None and ref:
                is_q = ("?" in ref)
            records.append(
                ClipRecord(
                    id=cid,
                    source_dataset="custom/phone_field",
                    group_id=f"custom:{item.get('speaker_id') or 'speaker_1'}",
                    audio_path=ap.as_posix(),
                    language=str(item.get("language") or "hi-IN"),
                    cohort_tag=str(item.get("cohort_tag") or "custom_noisy_phone"),
                    reference_text=ref,
                    prev_turn_text=str(item.get("prev_turn_text") or ""),
                    speaker_id=str(item.get("speaker_id") or f"custom_spk_{idx}"),
                    is_question=is_q,
                    dataset_type="custom_real_phone",
                )
            )

    for ap in sorted(base.iterdir()):
        if not ap.is_file() or ap.suffix.lower() not in audio_exts:
            continue
        if ap.resolve().as_posix() in seen:
            continue
        txt_sidecar = ap.with_suffix(".txt")
        ref = txt_sidecar.read_text(encoding="utf-8").strip() if txt_sidecar.exists() else ""
        records.append(
            ClipRecord(
                id=f"custom_{ap.stem}",
                source_dataset="custom/phone_field",
                group_id="custom:speaker_1",
                audio_path=ap.as_posix(),
                language="hi-IN",
                cohort_tag="custom_noisy_phone",
                reference_text=ref,
                is_question=("?" in ref) if ref else None,
                dataset_type="custom_real_phone",
            )
        )
    return records


def save_manifest(records: list[ClipRecord], out_path: str | Path = "data/manifest.jsonl") -> Path:
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        for rec in records:
            dumped = rec.model_dump()
            if dumped.get("audio_path"):
                dumped["audio_path"] = Path(dumped["audio_path"]).as_posix()
            f.write(json.dumps(dumped, ensure_ascii=False) + "\n")
    return p


def load_manifest(path: str | Path = "data/manifest.jsonl") -> list[ClipRecord]:
    p = Path(path)
    if not p.exists():
        return []
    out: list[ClipRecord] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            out.append(ClipRecord(**json.loads(line)))
    return out
