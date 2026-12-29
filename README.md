<div align="center">

<img src="docs/assets/logo.png" alt="VaaniEval logo" width="64" height="64" />

# VaaniEval

**Find the Indian voice calls that quietly broke, fix your ASR setup, and protect live callers before your bot acts.**

*Open-source Voice QA, Auto-Fix, and Real-Time Audio Guardrail built for Hindi, Marathi, Tamil, Hinglish, and Indian telephony.*

[![Live Demo](https://img.shields.io/badge/Live%20Demo-vaanieval--wheat.vercel.app-2F81F7.svg?style=flat-square)](https://vaanieval-wheat.vercel.app)
[![Watch Demo](https://img.shields.io/badge/Product%20Demo-Watch%201080p-16A34A.svg?style=flat-square)](https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4)
[![License: MIT](https://img.shields.io/badge/License-MIT-0B0C0E.svg?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-2F81F7.svg?style=flat-square)](pyproject.toml)
[![Track: Open Initiative](https://img.shields.io/badge/Sarvam%20Hackathon-Open%20Initiative-0B0C0E.svg?style=flat-square)](#license--attribution)

[**Try Live Demo ↗**](https://vaanieval-wheat.vercel.app) · [**Watch Product Demo ▶**](https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4) · [What It Does](#what-vaanieval-actually-does) · [Live App Walkthrough](#live-product-walkthrough) · [5-Line Live Guardrail](#5-line-live-guardrail-vaaniguard) · [Run Locally](#run-locally) · [Benchmarks & Rigor](#benchmarks--statistical-methodology)

</div>

---

## Try It Live in 10 Seconds (Zero Install)

Open **[vaanieval-wheat.vercel.app](https://vaanieval-wheat.vercel.app)** — no login, no API keys, no local setup:

1. **Test your own microphone live:** Click **Guardrail → Record mic** (or drop any `.wav`/`.mp3`) to watch browser-native Fourier DSP analyze your audio in real time — live frequency spectrum, background noise, 50 Hz hum, mid-sentence cutoff check, and the exact Hindi/Marathi/English fallback reply the bot should speak.
2. **Try real Indian Voice AI traps:** On the **Guardrail** tab, click any preset in the **Interactive Beyond-WER Playground** (`Tamil ₹100→₹1`, `पाँच सौ → 500`, `Negation drop`, `Loop hallucination`) or type your own Hindi/Marathi/Tamil/Hinglish text to see why standard WER fails and how VaaniEval grades it.
3. **Replay real broken calls:** Click **Traces** → hit **Play** on any flagged recording to hear the caller alongside its STFT spectrogram, pitch contour, and root-cause fix.

---

## Watch the Product Demo

<div align="center">

<a href="https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4">
  <img src="docs/assets/launch-video-poster.png" alt="Watch VaaniEval Product Demo (1080p)" width="100%" />
</a>

<sub>
  <strong>Product Demo Film (1080p)</strong> narrated with Sarvam <code>bulbul:v4-flash</code> ·
  <a href="https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4"><strong>Watch 1080p MP4 ↗</strong></a> ·
  <a href="web/public/demo/vaanieval-launch.mp4">Repo MP4</a>
</sub>

</div>

---

## The Problem VaaniEval Solves

Voice AI teams in India handle thousands of customer calls a day — order confirmations, refunds, clinic bookings, delivery rescheduling. Standard **Word Error Rate (WER)** breaks on these calls in both directions:

| What Actually Happened on a Real Call | What Standard WER Does | What VaaniEval Does |
| :--- | :--- | :--- |
| Caller says **`"पाँच सौ रुपये"`**, ASR writes **`"500 रुपये"`** | Screams *error* (false alarm) | Marks **Harmless Drift** — safe to ignore |
| Caller says **`"order cancel mat karo"`**, ASR drops **`"mat"`** | Looks like a tiny 1-word edit | Flags **Negation Flip** immediately |
| Tamil order call: **`₹100` delivery charge** transcribed as **`₹1`** | Barely moves overall WER | Catches **Financial Amount Drop** as a deceptive pass |
| Caller asks **`"refund approved?"`**, ASR writes **`"refund approved."`** | 0% word error — silent pass | Detects **`?` vs `.` Prosody Flip** via pitch + context |
| Brand **`"Deja Vu"`** mangled to **`"Dejagu"`** & **`"Dejahub"`** in one call | Buried in average WER | Extracts missed words and tests **Auto-Fix** before deploy |
| Caller speaks next to a fan or gets cut off mid-sentence | Blames the language model | Flags **Acoustic / VAD Cutoff** → asks caller to repeat |

---

## What VaaniEval Actually Does (4-Step Loop)

1. **Inspect & Triage (`Traces`):** Instead of listening to thousands of calls, VaaniEval analyzes real audio waveforms (frequency spectrum, phone-line bandwidth, 50 Hz fan hum, mid-sentence cutoffs, and pitch contours) and sorts every failing call into **why** it broke — **Acoustic**, **Linguistic / Vocabulary**, **Prosody (`?` vs `.`)**, or **API Outage** — so engineers open the top 10 broken calls first.
2. **Real Telephony Reality Check (`Overview`):** Audited on real Indian D2C order-confirmation calls across Hindi, Indian English, and Tamil (kept strictly local and PII-free). Fourier analysis even caught hidden 8 kHz phone-line audio inside 48 kHz exports and calibrated `VaaniGuard` so clean Indian phone lines don't trigger false alarms.
3. **Auto-Fix & Verify Before Shipping (`Auto-Fix`):** Mines missed Hinglish and domain words directly from failing transcripts, switches `saaras:v4` into `codemix` mode with ranked keyterms, and runs a controlled before/after check so you never deploy a broken prompt tweak.
4. **Protect Live Calls (`Guardrail`):** Drops into any Python voice agent in 5 lines. Runs locally on CPU *while* `saaras:v4` is already transcribing — adding zero lag — and tells your bot whether to **`PROCEED`**, **`CONFIRM`** intent, **`RETRY`** in Hindi/Marathi/English, or **`ESCALATE`** to a human.

---

## Live Product Walkthrough

### 1. Overview & Real Telephony Field Audit

At-a-glance health across real speech recordings, interactive before/after Hinglish audio playback, and anonymized catches from real Indian D2C telephony calls (dark & light themes).

<img src="docs/assets/overview-dark.png" alt="VaaniEval Overview Dashboard" width="100%" />

<details>
<summary><strong>View Light Theme</strong></summary>
<br />
<img src="docs/assets/overview-light.png" alt="VaaniEval Overview Dashboard (Light Mode)" width="100%" />
</details>

### 2. Call Traces & Forensic Audio Inspector

Filter calls by failure type, language dataset, or question vs. statement turns. Click any row to replay the audio alongside its STFT spectrogram, pitch contour (`F0`), Welch power spectrum, and exact diagnosis.

<img src="docs/assets/traces-inspector.png" alt="VaaniEval Call Traces & Forensic Inspector" width="100%" />

### 3. Auto-Fix Copilot (Before & After Proof)

Compare default transcription, `codemix` mode, and domain `keyterms` side-by-side on the exact same recordings — and copy the extracted `saaras:v4` keyterm list in one click.

<img src="docs/assets/autofix-ablation.png" alt="VaaniEval Auto-Fix Comparison" width="100%" />

### 4. Live Browser Mic Tester, Beyond-WER Playground & `VaaniGuard` SDK

Speak directly into your microphone (or drop a recording) right in the browser, test Indian language failure traps live, audition native `bulbul:v4-flash` recovery prompts, and copy the 5-line SDK.

<img src="docs/assets/guardrail-sdk.png" alt="VaaniEval Live Guardrail Tester & Beyond-WER Playground" width="100%" />

---

## 5-Line Live Guardrail (`VaaniGuard`)

Runs locally on pure CPU in parallel with `saaras:v4` STT — zero network calls, zero LLM cost, zero added wait time:

```python
from vaanieval import VaaniGuard

guard = VaaniGuard.from_bundle("models/", cost_fn=5.0, cost_fp=1.0)

text, decision = await guard.check_parallel_with_stt(
    "call.wav",
    stt_coro=transcribe_with_sarvam("call.wav"),
    prev_turn="Your refund was processed yesterday.",
)

if decision.action in ("RETRY", "CONFIRM"):
    speak(decision.suggested_reply)  # Natural Hindi / Marathi / English recovery line
```

- **Acoustic / VAD cutoff / silence hallucination** → `RETRY` (*"Thoda shor aa raha hai, kya aap ek baar phir se bol sakte hain?"* / *"Aapki aawaj beech mein kat gayi..."*)
- **Ambiguous `?` vs `.` pitch contour** → `CONFIRM` (*"Just confirm kar raha hoon — kya aap ye pooch rahe hain ya confirm kar rahe hain?"*)
- **Borderline audio confidence** → `CONFIRM` (*"Just confirm kar raha hoon — kya maine aapko sahi suna?"*)
- **Unusual out-of-distribution audio** → `ESCALATE` (*"Main aapko abhi ek team member se connect kar raha hoon."*)

---

## Run Locally

```bash
# 1. Install & run the offline test suite
pip install -e ".[dev]"
pytest -q

# 2. (Optional) Add your Sarvam API key for live saaras:v4 / bulbul:v4-flash sweeps (.env is gitignored)
cp .env.example .env

# 3. Launch the local dashboard + FastAPI backend at http://127.0.0.1:8080
cd web && npm install && npm run build && cd ..
vaanieval serve --port 8080
```

### Core CLI Commands

| Command | What It Does |
| :--- | :--- |
| `vaanieval fetch` | Pull balanced real `CC-BY-4.0` Hindi, Marathi & Hinglish slices (+ optional local calls in `data/custom/`) |
| `vaanieval run --target sarvam\|webhook\|whisper` | Analyze acoustics, pitch, and transcribe calls with SQLite caching & credit caps |
| `vaanieval triage --run runs/baseline.json --top 10` | Rank the top broken calls to listen to first (works even with zero transcripts/labels) |
| `vaanieval autofix --run runs/sarvam_baseline.json` | Extract up to 50 missed domain/Hinglish keyterms for `saaras:v4` |
| `vaanieval compare <base.json> <cand.json>` | CI regression gate (`PASS` / `INCONCLUSIVE` / `REGRESSED`) for pull requests |
| `vaanieval predict <audio.wav>` | Run `VaaniGuard` on a single recording on CPU |
| `vaanieval report <run.json> --html out/report.html` | Export a standalone single-file HTML audit report |
| `vaanieval serve --port 8080` | Serve the dashboard + local FastAPI endpoints (`/api/predict`, `/api/transcribe`, `/api/runs`) |

---

## Benchmarks & Statistical Methodology

VaaniEval is backed by real public `CC-BY-4.0` datasets (`sarvamai/indic-diarbench`, `dianavdavidson/MUCS-Hinglish`), real Indian telephony field validation, portable JSON model weights, and zero synthetic noise. Expand below for every verified number, confidence interval, and honest negative result.

<details>
<summary><strong>Expand Full Verified Benchmarks, 3-Arm Ablation, Telephony Field Numbers & Architecture</strong></summary>

### 1. Headline Verified Results

| Benchmark | Result | Details |
| :--- | :--- | :--- |
| **Scorer Meta-Calibration (`42` traps)** | **`AUC = 0.994`** vs Vanilla WER **`0.612`** | `ΔAUC = +0.382` · `Cohen's κ = 0.901` · `0.0%` false-positive rate on valid Indic variants |
| **Real Speech Corpus** | **`132` real `CC-BY-4.0` clips** | `19` speaker/recording groups · `n_eff = 69.8` · `0` synthetic noise clips |
| **`saaras:v4` vs `VaaniGuard` Latency** | **`21.1 ms` CPU** vs **`264.9 ms` STT** | `12.5×` faster than STT → `~0 ms` net added call latency in parallel |
| **8 kHz PSTN Field Calibration (`4` calls, `45` turns)** | **False alerts `95.6% → 20.0%` (`-75.6 pp`)** | Audited across real `hi-IN`, `en-IN`, `ta-IN` D2C calls (`>3.4 kHz` median `0.03%`) |
| **Offline Verification Suite** | **`34 passed, 1 skipped`** | Covers Indic scorer (8 languages), PSTN guard, portable weights, FastAPI security, fault suite |

### 2. Controlled 3-Arm Hinglish Ablation (`MUCS-Hinglish`, `n = 28`)

| Arm | Configuration | Vanilla WER | Fair Indic WER | Pass Rate | Median Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Arm A** | `mode=transcribe` (no keyterms) | `68.4%` | `67.4%` | `0.0%` | `287.6 ms` |
| **Arm B** | `mode=codemix` only | `52.2%` | **`51.1%`** (`-16.3 pp`) | **`10.7%`** | `271.0 ms` |
| **Arm C** | `mode=codemix` + 25 mined `keyterms` | **`52.0%`** | **`50.9%`** (`-0.2 pp` extra) | **`10.7%`** | **`250.6 ms`** |

*Honest finding:* `98.6%` of the `-16.5 pp` Hinglish WER drop came from switching `mode=transcribe → mode=codemix` (`C vs B` = `INCONCLUSIVE`, Exact McNemar `p = 1.0`). Isolating both levers prevented falsely crediting keyterms.

### 3. Real Indian Telephony Field Catches (`4` Production Calls · PII-Free)

- **Silent Financial Amount Drop (`ta-IN`):** On a live `₹399 + ₹100 = ₹499` order call, `mode=codemix` silently turned `₹100 delivery charge` into `₹1 delivery charge` — caught immediately by VaaniEval's numeric entity gate.
- **D2C Brand Drift Without Keyterms (`hi-IN`):** Blind `mode=codemix` mangled `"Deja Vu"` into `"Dejagu"` (Turn 12) and `"Dejahub"` (Turn 14) on the same call.
- **Live `?` vs `.` Prosody Flip (`hi-IN`):** Statement vs. question punctuation flipped between modes; `VaaniGuard` flagged the exact turn for intonation confirmation.
- **Hidden 8 kHz Narrowband Inside 48 kHz Container:** Welch PSD exposed `0.025%` energy `>3.4 kHz` inside a `48 kHz` export, driving `VaaniGuard`'s narrowband PSTN calibration (`-75.6 pp` false-alert drop).

### 4. `sarvam-105b` Judge Audit & Honest Negative ML Results

- **`sarvam-105b` (`temp=0`, 2× per pair, `0%` flip rate):** Caught `"cancel mat karo"` negation drop, but **missed** both `"refund approved?" → "refund approved."` and `"Dolo" → "Dolon"` — proving deterministic acoustic + entity checks catch failures LLM judges miss.
- **Native `bulbul:v4-flash` prompts (`aayan_hi_conversational`):** `hi_retry` (`34.4 dB`), `hi_confirm` (`42.4 dB`), `mr_retry` (`50.0 dB`), `en_retry` (`17.2 dB`).
- **Honest ML audit (`models/model_card.json`):** On clean studio/podcast HF corpora (`median SNR 26.5 dB`), wideband acoustic-only `LR AUC = 0.448` (`SNR-only = 0.584`) because `saaras:v4` is already noise-resistant on clean audio; conversational Hindi/Marathi WH-questions often fall in pitch (`Text + Prev-Turn AUC = 0.649`, `Fusion = 0.612`, `F0-only = 0.476`). Full system architecture lives in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

</details>

---

## License & Attribution

- **Code:** [MIT License](LICENSE) — built for the **Sarvam AI Year-End Hackathon (`Open Initiative`)**.
- **Public Datasets (`CC-BY-4.0`):** [`sarvamai/indic-diarbench`](https://huggingface.co/datasets/sarvamai/indic-diarbench) (Sarvam AI) and [`dianavdavidson/MUCS-Hinglish`](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish).
- **Private Field Recordings:** Analyzed strictly locally inside gitignored `data/custom/` — zero raw audio or customer PII committed.
