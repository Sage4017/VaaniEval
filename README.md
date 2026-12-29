<div align="center">

<img src="docs/assets/logo.png" alt="VaaniEval logo" width="68" height="68" />

# VaaniEval

**Find the Indian voice calls that quietly broke, fix your ASR setup before shipping, and protect live callers before your bot acts.**

*Open-source Voice QA, Auto-Fix Copilot, and Real-Time CPU Audio Guardrail built for Indian Voice AI (`hi-IN`, `mr-IN`, `ta-IN`, `te-IN`, `kn-IN`, `bn-IN`, `gu-IN`, `pa-IN`, and Hinglish).*

[![Live Demo](https://img.shields.io/badge/Live%20Demo-vaanieval--wheat.vercel.app-2F81F7.svg?style=flat-square)](https://vaanieval-wheat.vercel.app)
[![Live Walkthrough](https://img.shields.io/badge/Live%20Walkthrough-2%3A01%201080p-16A34A.svg?style=flat-square)](https://vaanieval-wheat.vercel.app/demo/vaanieval-product-demo.mp4)
[![Launch Film](https://img.shields.io/badge/Launch%20Film-0%3A55%201080p-0B0C0E.svg?style=flat-square)](https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4)
[![Tests](https://img.shields.io/badge/pytest-34%20passed-22C55E.svg?style=flat-square)](tests/)
[![License: MIT](https://img.shields.io/badge/License-MIT-0B0C0E.svg?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-2F81F7.svg?style=flat-square)](pyproject.toml)
[![Track: Open Initiative](https://img.shields.io/badge/Sarvam%20Hackathon-Open%20Initiative-0B0C0E.svg?style=flat-square)](#license--attribution)

[**Try Live Demo ↗**](https://vaanieval-wheat.vercel.app) · [**Live Walkthrough (2:01) ▶**](https://vaanieval-wheat.vercel.app/demo/vaanieval-product-demo.mp4) · [**Launch Film (0:55) ▶**](https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4) · [Real-Call Failures](#why-indian-voice-agents-fail-silently) · [Live Walkthrough](#live-product-walkthrough) · [5-Line Guardrail SDK](#5-line-live-guardrail-vaaniguard) · [CLI & API](#cli--local-api-reference) · [Benchmarks](#benchmarks--statistical-methodology)

</div>

---

## Try It Live in 10 Seconds (Zero Install, Zero API Keys)

Open **[vaanieval-wheat.vercel.app](https://vaanieval-wheat.vercel.app)** in Chrome, Edge, or Safari and try all four live workflows immediately:

1. **Test your own microphone live (`Guardrail` tab):** Click **Record mic** (or drop any `.wav`/`.mp3`/`.webm` file). Our browser-native **Web Audio Fourier DSP** analyzes your recording locally in `<25 ms` — rendering your live **Welch power spectrum (30 Hz–8 kHz)**, blind SNR, 50 Hz ceiling-fan hum score, mid-sentence cutoff check, and the exact Hindi/Marathi/English recovery line your bot should speak.
2. **Break standard WER yourself (`Guardrail` → Interactive Beyond-WER Playground):** Click any one-click trap (**`Tamil ₹100→₹1`**, **`पाँच सौ → 500`**, **`Negation drop`**, **`Loop hallucination`**) or type your own Hindi, Marathi, Tamil, Telugu, Kannada, Bengali, Gujarati, or Hinglish text to compare **Vanilla WER vs. VaaniEval Fair WER** on every keystroke.
3. **Replay real broken Indian calls (`Traces` tab):** Filter by **Acoustic**, **Linguistic**, or **Prosody flips**, click any trace, and press **Play** to listen to the real recording alongside its STFT spectrogram, speaker-normalized pitch contour (`F0`), and exact root-cause fix.
4. **Compare Before & After Auto-Fix (`Auto-Fix` tab):** Toggle between `saaras:v4` default `transcribe`, `mode=codemix`, and mined domain `keyterms` on real Hinglish speech and copy the ranked keyterm prompt in one click.

---

## Watch VaaniEval in Action

<table>
  <tr>
    <td width="50%" align="center" valign="top">
      <a href="https://vaanieval-wheat.vercel.app/demo/vaanieval-product-demo.mp4">
        <img src="docs/assets/product-demo-poster.png" alt="Watch VaaniEval 2-minute Live Product Walkthrough (1080p)" width="100%" />
      </a>
      <br />
      <strong>Live Product Walkthrough (2:01 · 1080p)</strong><br />
      <sub>Real screen tour of <code>vaanieval-wheat.vercel.app</code> · Sarvam Voice Cloning<br />
      <a href="https://vaanieval-wheat.vercel.app/demo/vaanieval-product-demo.mp4"><strong>Watch MP4 ↗</strong></a> ·
      <a href="web/public/demo/vaanieval-product-demo.mp4">Repo Copy (11.2 MB)</a></sub>
    </td>
    <td width="50%" align="center" valign="top">
      <a href="https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4">
        <img src="docs/assets/launch-video-poster.png" alt="Watch VaaniEval 55-second Launch Film (1080p)" width="100%" />
      </a>
      <br />
      <strong>Product Launch Film (0:55 · 1080p)</strong><br />
      <sub>Story-first launch showcase · Sarvam <code>bulbul:v4-flash</code> (48 kHz)<br />
      <a href="https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4"><strong>Watch MP4 ↗</strong></a> ·
      <a href="web/public/demo/vaanieval-launch.mp4">Repo Copy (7.63 MB)</a></sub>
    </td>
  </tr>
</table>

---

## Why Indian Voice Agents Fail Silently

Indian voice AI teams handle thousands of daily phone calls — UPI & order confirmations, loan reminders, clinic appointments, and delivery rescheduling. Standard **Word Error Rate (WER)** breaks on these calls in both directions:

| Real Call Scenario | What Standard WER Does | What VaaniEval Does |
| :--- | :--- | :--- |
| Caller says **`"पाँच सौ रुपये"`**, ASR writes **`"500 रुपये"`** | Flags 40–100% error (false alarm) | Classifies as **`Harmless Drift`** — safe to ignore |
| Caller says **`"order cancel mat karo"`**, ASR drops **`"mat"`** | Tiny 1-word edit — silently passes | Flags **`Negation Flip`** immediately (across 8 Indic languages) |
| **Real Tamil order call:** **`₹100` delivery charge** transcribed as **`₹1`** | Barely moves overall WER (`399 + 1 ≠ 499`) | Flags **`Financial Amount Drop`** as a deceptive WER pass |
| **Real Hindi call:** Caller asks **`"refund approved?"`** → ASR writes **`"refund approved."`** | 0% word error — silent pass | Detects **`?` vs `.` Prosody Flip** using pitch (`F0`) + previous turn |
| **Real D2C call:** Brand **`"Deja Vu"`** mangled to **`"Dejagu"`** & **`"Dejahub"`** in one call | Buried in average WER | Mines missed brand words and tests **`Auto-Fix`** before shipping |
| Caller speaks under a ceiling fan, on an 8 kHz phone line, or gets cut off mid-sentence | Blames the ASR/LLM prompt | Flags **`Acoustic / VAD Cutoff`** → tells bot to ask caller to repeat |
| ASR emits **`"धन्यवाद धन्यवाद धन्यवाद"`** on near-silence or API returns `429`/`503` | Silently logs a blank or garbage turn | Flags **`Hallucination Loop`** or **`System Fault`** with typed alerts |

---

## How VaaniEval Works (4-Step Product Loop)

VaaniEval replaces manual call-listening and misleading WER averages with a closed 4-stage QA loop:

### 1. Root-Cause Failure Triage (5 Actionable Buckets)

Instead of dumping a single accuracy score, VaaniEval tells your engineering team **why** a call failed — because every bucket requires a completely different fix:

| Bucket | What Went Wrong | How VaaniEval Detects It | Recommended Engineering Fix |
| :--- | :--- | :--- | :--- |
| **`ACOUSTIC_FAIL`** | Bad phone line, background noise, 50 Hz fan hum, clipping, silence hallucination, or mid-word VAD cutoff | Fourier STFT & Welch PSD, blind SNR, 50/100/150 Hz hum z-score, final-80 ms VAD tail-cutoff ratio | Don't touch prompts — trigger **`VaaniGuard RETRY`** prompt in caller's language |
| **`LINGUISTIC_DOMAIN_FAIL`** | Clean audio, but ASR dropped a negation, corrupted a rupee amount, or mangled Hinglish/brand terms | Unicode-safe 8-language Indic normalizer, whole-word negation guard, numeric/unit entity check, ASR-diff mining | Run **`Auto-Fix`** (`mode=codemix` + extracted domain `keyterms`) and verify via CI gate |
| **`PROSODY_FLIP`** | Words matched, but a question (`?`) flipped into a statement (`.`) or vice versa | Speaker-normalized final-phrase pitch contour (`F0`) + previous-turn dialogue context | Trigger **`VaaniGuard CONFIRM`** (*"Were you asking or confirming that?"*) before acting |
| **`SYSTEM_FAULT`** | Provider `429` rate limit, `402` quota exhaustion, `500`/`503` outage, or `ReadTimeout` | Typed adapter fault handling (never turns outages into silent empty strings) | Backoff with `Retry-After` on `429`/5xx; hard alert on `402` |
| **`HARMLESS_DRIFT` / `PASS`** | Script/numeral equivalence (`पाँच सौ` vs `500`, `बॅलन्स(balance)`, Devanagari nukta) | Indic normalizer + alias matching | Ignore safely — route on fast default path |

> **Works even with ZERO transcripts or labels:** On unlabeled production recordings, `vaanieval triage` ranks the top calls to listen to first using pure acoustic anomalies, `F0` intonation uncertainty, VAD cutoffs, and provider faults — so teams inspect **10 calls instead of 10,000**.

---

## Live Product Walkthrough

### 1. Overview Dashboard & Real Indian Telephony Field Audit

Tracks live verification status, 5-bucket triage volume, an interactive Hinglish before/after audio comparison card, calibration & cohort health, and an anonymized **Real Indian Telephony Field Validation** audit across 4 real production D2C order calls (`hi-IN`, `en-IN`, `ta-IN`).

<img src="docs/assets/overview-dark.png" alt="VaaniEval Overview Dashboard (Dark Mode)" width="100%" />

<details>
<summary><strong>View Light Theme</strong></summary>
<br />
<img src="docs/assets/overview-light.png" alt="VaaniEval Overview Dashboard (Light Mode)" width="100%" />
</details>

### 2. Call Traces & Forensic Audio Inspector

Searchable trace table filtered by failure bucket, dataset, or turn type (`?` vs `.`). Selecting any row opens the forensic inspector: custom Web Audio waveform player, STFT spectrogram + Welch PSD side panel, speaker-normalized `F0` pitch contour, blind SNR, >3.4 kHz consonant clarity, and concrete diagnosis. When running locally (`vaanieval serve`), a run selector lets you switch seamlessly between saved JSON runs under `runs/`.

<img src="docs/assets/traces-inspector.png" alt="VaaniEval Call Traces & Forensic Audio Inspector" width="100%" />

### 3. Auto-Fix Copilot (Controlled 3-Arm Proof)

Extracts missed Hinglish and domain words directly from failing turns (via metadata OR automatic ASR token diffs on custom recordings), isolates **`mode=codemix`** from **`keyterms`** so you know *which* lever actually improved accuracy, and lets you copy the ready-to-paste `saaras:v4` keyterm payload in one click.

<img src="docs/assets/autofix-ablation.png" alt="VaaniEval Auto-Fix Copilot & 3-Arm Ablation" width="100%" />

### 4. Live Browser Mic Tester, Beyond-WER Playground & `VaaniGuard` SDK

Test live recordings right in your browser with zero server setup (Radix-2 Welch PSD + SNR + 50 Hz hum + VAD cutoff + 8 kHz PSTN calibration), explore real Indian failure traps interactively in the **Beyond-WER Playground**, audition native `bulbul:v4-flash` recovery prompts, and copy the 5-line Python SDK.

<img src="docs/assets/guardrail-sdk.png" alt="VaaniEval Live Browser Guardrail, Playground & SDK" width="100%" />

---

## 5-Line Live Guardrail (`VaaniGuard`)

Offline evals can't save a caller currently standing next to an auto-rickshaw. **`VaaniGuard`** runs locally on pure CPU in parallel with `saaras:v4` STT — zero extra network hops, zero LLM calls, and **~0 ms net added call latency** (`21.1 ms` CPU vs `264.9 ms` STT). It loads portable JSON weights (`models/model_weights.json`) with zero `scikit-learn` runtime lock-in.

```python
from vaanieval import VaaniGuard

# Tune cost_fn vs cost_fp for your domain (e.g. wrong refund costs 5x more than asking to confirm)
guard = VaaniGuard.from_bundle("models/", cost_fn=5.0, cost_fp=1.0)

text, decision = await guard.check_parallel_with_stt(
    "call.wav",
    stt_coro=transcribe_with_sarvam("call.wav"),
    prev_turn="Your refund was processed yesterday.",
    language="hi-IN",
)

if decision.action in ("RETRY", "CONFIRM", "ESCALATE"):
    speak(decision.suggested_reply)  # Plays natural Hindi / Marathi / English recovery line
```

### Guardrail Decision Actions & Regional Recovery Prompts

| Action | Trigger Condition | Example `suggested_reply` (`hi-IN`) |
| :--- | :--- | :--- |
| **`PROCEED`** | Clean wideband OR calibrated 8 kHz PSTN audio (`risk < τ*`) | *(none — continue agent flow)* |
| **`CONFIRM`** *(Audio)* | Borderline acoustic confidence (`risk >= τ*`) | *"Just confirm kar raha hoon — kya maine aapko sahi suna? Ek baar confirm kar dijiye."* |
| **`CONFIRM`** *(Prosody)* | Ambiguous `?` vs `.` pitch contour (`P(question) ∈ [0.35, 0.68]`) | *"Just confirm kar raha hoon — kya aap ye pooch rahe hain ya confirm kar rahe hain?"* |
| **`RETRY`** *(Noise / Loop)* | High noise, severe clipping, silence hallucination, or repetition loop | *"Thoda shor aa raha hai, kya aap ek baar phir se bol sakte hain?"* |
| **`RETRY`** *(VAD Cutoff)* | Mid-sentence telephony cutoff (`tail_cutoff_ratio >= 0.90`) | *"Aapki aawaj beech mein kat gayi — kya aap aakhiri baat phir se bol sakte hain?"* |
| **`ESCALATE`** | Out-of-distribution acoustic profile (`LedoitWolf` Mahalanobis `d² > χ²₀.₉₉`) | *"Main aapko abhi ek team member se connect kar raha hoon."* |

*(Full native prompt sets are included for **`hi-IN`**, **`mr-IN`**, and **`en-IN`**.)*

---

## Use VaaniEval With Your Own Voice Agent & Calls

### 1. Audit Your Own Private Phone Recordings (Zero PII Uploaded)

Drop `.wav`, `.mp3`, `.m4a`, `.webm`, `.ogg`, or `.flac` recordings into `data/custom/` (already in `.gitignore` so raw customer audio never touches git). Optionally add matching `.txt` sidecar transcripts or a `metadata.jsonl` file:

```bash
# Include your custom calls in the manifest and run Fourier + F0 + saaras:v4 triage
vaanieval fetch --custom-dir data/custom --out data/manifest.jsonl
vaanieval run --manifest data/manifest.jsonl --target sarvam --max-credits 25 --out runs/custom_audit.json
vaanieval triage --run runs/custom_audit.json --top 10 --out runs/top10.json
vaanieval autofix --run runs/custom_audit.json --out runs/custom_keyterms.json
```

### 2. Evaluate Your Own Voice-Agent Webhook or Local Whisper

VaaniEval is not locked to Sarvam — benchmark any custom HTTP STT/voice endpoint or compare against local `faster-whisper`:

```bash
# Benchmark your own custom HTTP endpoint (POST multipart audio -> JSON {"text": "..."})
vaanieval run --manifest data/manifest.jsonl --target webhook --webhook-url http://127.0.0.1:9000/stt --out runs/my_agent.json

# Benchmark local faster-whisper baseline (optional: pip install -e ".[whisper]")
vaanieval run --manifest data/manifest.jsonl --target whisper --whisper-size small --out runs/whisper_small.json

# Gate a candidate config change in CI (exits 0 on PASS/INCONCLUSIVE, 1 on REGRESSED)
vaanieval compare runs/my_agent.json runs/my_agent_v2.json
```

### 3. Automated GitHub Actions Regression Gate

[`.github/workflows/vaanieval.yml`](.github/workflows/vaanieval.yml) runs on every push and pull request:
- Offline `pytest` verification suite (Python 3.11)
- Meta-calibration gate (`vaanieval calibrate`)
- Paired 3-state regression gate (`vaanieval compare`)
- Frontend TypeScript & Vite production build check (Node 22)

---

## System Architecture

VaaniEval separates **deterministic Fourier DSP & statistical gates** from **live API calls**, backed by a content-addressed SHA-256 SQLite WAL cache so re-runs cost zero credits.

```mermaid
flowchart LR
    A["Real Audio\n(CC-BY-4.0 / Custom PSTN / Browser Mic)"] --> B["Fourier DSP & F0\nSTFT · Welch PSD · Blind SNR\n50 Hz Hum · VAD Cutoff · F0 Pitch"]
    A --> C["ASR Adapters\nsaaras:v4 · Webhook · Whisper\n(SQLite WAL Cache + Fault Guard)"]
    B --> D["Beyond-WER Scorer & Triage\n8-Lang Indic Normalizer · Negations\nEntity Check · Loop Guard · 5 Buckets"]
    C --> D
    D --> E["Auto-Fix & CI Gate\nKeyterm Mining · 3-Arm Ablation\nExact McNemar & Wilson CI Gate"]
    B --> F["VaaniGuard Runtime\n21.1 ms CPU · 8 kHz PSTN Calibrated\nLedoitWolf OOD · Regional Prompts"]
    D --> G["Web Dashboard & Reports\nLive Browser DSP · Playground\nStandalone HTML Report"]
    E --> G
    F --> G
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the complete module map, leakage safeguards, and parallel sequence diagram.

---

## Quickstart (Run Locally)

```bash
# 1. Clone & install Python package + dev tools
git clone https://github.com/Sage4017/VaaniEval.git
cd VaaniEval
pip install -e ".[dev]"

# 2. Run the offline verification suite (zero API credits)
pytest -q

# 3. (Optional) Configure Sarvam API key for live saaras:v4 / bulbul:v4-flash sweeps
cp .env.example .env   # .env is gitignored and never committed

# 4. Build the web dashboard and launch the live local FastAPI + UI server
cd web && npm install && npm run build && cd ..
vaanieval serve --port 8080
# -> Open http://127.0.0.1:8080
```

---

## CLI & Local API Reference

### CLI Commands

| Command | Description |
| :--- | :--- |
| `vaanieval fetch` | Stream balanced Hindi/Marathi/Hinglish `CC-BY-4.0` slices (+ optional `data/custom/`) |
| `vaanieval run` | Run Fourier + `F0` + optional ASR sweep (`--target analysis-only\|sarvam\|webhook\|whisper`, `--dry-run`, `--max-credits`) |
| `vaanieval triage --run <json> --top 10` | Rank top-N calls to listen to first (works on labeled OR zero-label runs) |
| `vaanieval autofix --run <json>` | Extract up to `50` ranked `saaras:v4` `keyterms` from metadata or ASR token diffs |
| `vaanieval calibrate` | Verify VaaniEval vs. Vanilla WER across `42` labeled adversarial traps (`suites/calibration_controls.yaml`) |
| `vaanieval compare <base> <cand>` | 3-state statistical CI regression gate (`PASS` / `INCONCLUSIVE` / `REGRESSED`, exit `0`/`1`) |
| `vaanieval train` | Train `StratifiedGroupKFold` acoustic risk + balanced `?`/`.` prosody models & export portable `model_weights.json` |
| `vaanieval predict <audio>` | Score a single recording on CPU via `VaaniGuard` (`--bench` prints p50/p95 latency) |
| `vaanieval report <run> --html out/report.html` | Generate a self-contained single-file dark-mode HTML executive report |
| `vaanieval serve --port 8080` | Serve built dashboard + local FastAPI endpoints |

### Local FastAPI Endpoints (`vaanieval/server.py`)

| Endpoint | Description | Security & Performance Guards |
| :--- | :--- | :--- |
| `GET /api/health` | Live mode flag, Sarvam key status, model presence & SQLite cache stats | Zero key exposure; WAL context manager |
| `GET /api/runs` | Lists JSON files in `runs/` tagged with `is_eval_run`, clip count `n`, and live ASR flag | Read-only scoped to `runs/` |
| `GET /api/runs/{run_id}` | Returns a saved evaluation run JSON | `_safe_resolve_under` path-traversal & null-byte guard |
| `GET /api/audio/{run_id}/{filename}` | Serves audio or spectrogram PNG artifacts | Strict `run_id` validation + media extension allowlist |
| `POST /api/predict` | Live `VaaniGuard` + Fourier + `F0` + Welch PSD check for uploaded/mic audio | `≤5 MB`, `≤30 s`, mtime-cached model, single-pass FFT |
| `POST /api/transcribe` | Live cached `saaras:v4` STT on uploaded audio | Validated `mode` allowlist + SHA-256 SQLite cache |

### Repository Layout

```text
VaaniEval/
├── vaanieval/
│   ├── spectral.py          # Fourier STFT, Welch PSD, blind SNR, 50 Hz hum, VAD tail cutoff
│   ├── prosody.py           # Speaker-normalized F0 contour + prev_turn dialogue cues
│   ├── score.py             # 8-language Indic Beyond-WER scorer, negation/entity/loop guards
│   ├── triage.py            # Zero-label & labeled priority call ranking
│   ├── autofix.py           # Keyterm mining (metadata + ASR diff) & 3-state paired A/B gate
│   ├── guard.py             # 5-line VaaniGuard CPU SDK, 8 kHz PSTN calibration, LedoitWolf OOD
│   ├── predict.py           # StratifiedGroupKFold training, Platt scaling, portable JSON weights
│   ├── stats_utils.py       # Wilson CI, n_eff, Exact McNemar, BH FDR, Cohen's kappa, Bayes tau*
│   ├── server.py            # Hardened FastAPI server for live local mode
│   ├── cache.py             # Thread-safe WAL SQLite SHA-256 API cache & credit estimator
│   ├── report.py            # Self-contained single-file HTML report generator
│   └── adapters/            # sarvam.py (429 Retry-After, 402 hard stop), webhook.py, whisper_local.py
├── web/                     # React 18 + TS + Tailwind v4 + shadcn/ui + Browser Web Audio DSP
├── suites/                  # calibration_controls.yaml (42 traps) + fault_cases.yaml (API outages)
├── models/                  # Portable model_weights.json + model_card.json
├── tests/                   # 34 passing offline tests (Track A, Track B, FastAPI, real speech)
└── docs/                    # ARCHITECTURE.md + live product screenshots + launch video poster
```

---

## Benchmarks & Statistical Methodology

Every claim in VaaniEval is backed by real public `CC-BY-4.0` speech (`sarvamai/indic-diarbench`, `dianavdavidson/MUCS-Hinglish`), real Indian telephony field validation, and zero synthetic noise. Expand below for the full quantitative tables and honest negative results.

<details>
<summary><strong>Expand Full Verified Benchmarks, 3-Arm Ablation, Telephony Field Numbers & Honest Limitations</strong></summary>

### 1. Core Verified Metrics

| Benchmark | Result | Details |
| :--- | :--- | :--- |
| **Scorer Meta-Calibration (`42` traps)** | **`AUC = 0.994`** vs Vanilla WER **`0.612`** | `ΔAUC = +0.382` · `Cohen's κ = 0.901` · `0.0%` false positives on valid Indic variants |
| **Real Speech Corpus** | **`132` real `CC-BY-4.0` clips** | `19` speaker/recording groups · `n_eff = 69.8` · `0` synthetic noise clips |
| **`saaras:v4` vs `VaaniGuard` Latency** | **`21.1 ms` CPU** vs **`264.9 ms` STT** | `12.5×` faster than STT → `~0 ms` net added call latency in parallel |
| **8 kHz PSTN Field Calibration (`4` calls, `45` turns)** | **False alerts `95.6% → 20.0%` (`-75.6 pp`)** | Audited on real `hi-IN`, `en-IN`, `ta-IN` D2C calls (`>3.4 kHz` median `0.03%`) |
| **Offline Test Suite** | **`34 passed, 1 skipped`** | Scorer, PSTN guard, portable JSON weights, FastAPI security, fault injection, real speech |

### 2. Controlled 3-Arm Hinglish Ablation (`MUCS-Hinglish`, `n = 28`)

| Arm | Configuration | Vanilla WER | Fair Indic WER | Pass Rate | Median Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Arm A** | `mode=transcribe` (no keyterms) | `68.4%` | `67.4%` | `0.0%` | `287.6 ms` |
| **Arm B** | `mode=codemix` only | `52.2%` | **`51.1%`** (`-16.3 pp`) | **`10.7%`** | `271.0 ms` |
| **Arm C** | `mode=codemix` + 25 mined `keyterms` | **`52.0%`** | **`50.9%`** (`-0.2 pp` extra) | **`10.7%`** | **`250.6 ms`** |

*Empirical takeaway:* `98.6%` of the `-16.5 pp` Hinglish WER drop came from switching `mode=transcribe → mode=codemix` (`C vs B` = `INCONCLUSIVE`, Exact McNemar `p = 1.0`). Separating Arm B from Arm C prevented falsely attributing `codemix` gains to `keyterms`.

### 3. Real Indian Telephony Field Audit (`4` Production Calls · `5.7 min` · PII-Free)

- **Silent Financial Amount Drop (`ta-IN`):** On a live `₹399 + ₹100 = ₹499` order call, `saaras:v4` `mode=codemix` silently dropped two zeroes (`₹100 delivery charge → ₹1 delivery charge`) — caught immediately by VaaniEval's numeric entity gate.
- **Brand Hallucination Without Keyterms (`hi-IN`):** Blind `mode=codemix` mangled `"Deja Vu"` into `"Dejagu"` (Turn 12) and `"Dejahub"` (Turn 14) on the same call.
- **Live `?` vs `.` Prosody Flip (`hi-IN`):** Statement vs. question punctuation flipped between modes; `VaaniGuard` flagged that exact turn for intonation confirmation.
- **Hidden 8 kHz Narrowband Inside 48 kHz Container:** Welch PSD exposed `0.025%` energy `>3.4 kHz` inside a `48 kHz` export, leading directly to `VaaniGuard`'s narrowband PSTN calibration (`-75.6 pp` false-alert reduction).

### 4. `sarvam-105b` Judge Audit, Native TTS Prompts & Honest Limitations

- **`sarvam-105b` Judge (`temp=0`, 2× per pair, `0%` flip rate):** Caught `"cancel mat karo"` negation drop, but **missed** both `"refund approved?" → "refund approved."` and `"Dolo" → "Dolon"` — proving why deterministic acoustic + entity guards beat LLM-only judges.
- **Native `bulbul:v4-flash` recovery prompts (`aayan_hi_conversational`):** `hi_retry` (`34.4 dB`), `hi_confirm` (`42.4 dB`), `mr_retry` (`50.0 dB`), `en_retry` (`17.2 dB`).
- **Honest negative ML findings (`models/model_card.json`):** On clean studio/podcast HF corpora (`median SNR 26.5 dB`), wideband acoustic-only `LR AUC = 0.448` (`SNR-only = 0.584`) because `saaras:v4` is noise-resistant on clean audio; conversational Hindi/Marathi WH-questions often fall in pitch (`Text + Prev-Turn AUC = 0.649`, `Fusion = 0.612`, `F0-only = 0.476`).
- **Roadmap (intentionally not faked):** Real-time 2-speaker barge-in/diarization overlap and multi-turn caller frustration/emotion escalation.

</details>

---

## License & Attribution

- **Code:** [MIT License](LICENSE) — built for the **Sarvam AI Year-End Hackathon (`Open Initiative`)**.
- **Public Datasets (`CC-BY-4.0`):** [`sarvamai/indic-diarbench`](https://huggingface.co/datasets/sarvamai/indic-diarbench) (Sarvam AI) and [`dianavdavidson/MUCS-Hinglish`](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish).
- **Private Field Recordings:** Analyzed strictly locally inside gitignored `data/custom/` — zero raw audio or customer PII committed.
