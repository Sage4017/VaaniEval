<div align="center">

<img src="docs/assets/logo.png" alt="VaaniEval logo" width="64" height="64" />

# VaaniEval

**Voice QA & Auto-Fix Copilot for Indian Voice AI.**

*Analysis-only Fourier acoustics, calibrated beyond-WER grading, 3-arm controlled ablations, and a local CPU acoustic/conversational risk guard (`VaaniGuard`) on real `CC-BY-4.0` Hindi, Marathi, and Hinglish speech.*

[![Live Demo](https://img.shields.io/badge/Live%20Demo-vaanieval--wheat.vercel.app-2F81F7.svg?style=flat-square)](https://vaanieval-wheat.vercel.app)
[![License: MIT](https://img.shields.io/badge/License-MIT-0B0C0E.svg?style=flat-square)](LICENSE)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11+-2F81F7.svg?style=flat-square)](pyproject.toml)
[![Tests](https://img.shields.io/badge/pytest-26%2F26%20passed-22C55E.svg?style=flat-square)](tests/)
[![Datasets: CC-BY-4.0](https://img.shields.io/badge/Datasets-CC--BY--4.0-64748B.svg?style=flat-square)](#datasets--reproducibility)
[![Track: Open Initiative](https://img.shields.io/badge/Sarvam%20Hackathon-Open%20Initiative-0B0C0E.svg?style=flat-square)](#license--attribution)

[**Live Demo ↗**](https://vaanieval-wheat.vercel.app) · [**Launch Film ▶**](https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4) · [Product Tour](#product-tour) · [Results](#verified-benchmark-results) · [Architecture](#architecture) · [5-Line SDK](#5-line-vaaniguard-sdk) · [Quickstart](#quickstart)

<br />

<img src="docs/assets/hero-banner.png" alt="VaaniEval — Voice QA & Auto-Fix Copilot" width="100%" />

</div>

---

## Launch Film (0:50)

<div align="center">

<a href="https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4">
  <img src="docs/assets/launch-video-poster.png" alt="Watch VaaniEval 50-second 1080p Launch Film" width="100%" />
</a>

<sub>
  <strong>50-second 1080p launch film</strong> narrated with Sarvam <code>bulbul:v4-flash</code> (48 kHz) ·
  <a href="https://vaanieval-wheat.vercel.app/demo/vaanieval-launch.mp4"><strong>Watch 1080p MP4 ↗</strong></a> ·
  <a href="web/public/demo/vaanieval-launch.mp4">Repo MP4 (6.97 MB)</a>
</sub>

</div>

---

## Why VaaniEval?

Standard **Word Error Rate (WER)** breaks on Indian Voice AI in two costly ways:

1. **False alarms on valid Indic text:** `"पाँच सौ"` vs `"500"` or Hinglish code-switches score **40–100% WER** even though the transcript is completely correct.
2. **Silent misses on catastrophic flips:** `"cancel mat karo"` → `"cancel karo"`, `"refund approved?"` → `"refund approved."`, and `"Dolo"` → `"Dolon"` look like tiny 1-word edits to WER — and even **`sarvam-105b`** missed both the `?` vs `.` prosody flip and the medicine brand swap.

**VaaniEval** replaces blind WER averages with a closed **4-step QA loop**:

1. **Analyze** real audio with Fourier STFT, Welch PSD, blind SNR, 50/100/150 Hz hum z-scores, and speaker-normalized `F0` contours + `prev_turn` context (**zero synthetic noise**).
2. **Triage** every call into one of **6 outcome statuses** (4 active failure buckets: `ACOUSTIC_FAIL`, `LINGUISTIC_DOMAIN_FAIL`, `PROSODY_FLIP`, `SYSTEM_FAULT`, plus `PASS` and `HARMLESS_DRIFT`).
3. **Auto-Fix & Verify** with a clean **3-arm ablation** (isolating `mode=codemix` from extracted `saaras:v4` `keyterms`) gated by speaker-cluster bootstrap CIs, `n_eff`, and Exact McNemar.
4. **Guard in Production** with a pure-CPU **`VaaniGuard`** acoustic & conversational risk guard that can run concurrently with STT (hides guard latency when STT is slower than the guard; ~21 ms p50 measured on the benchmark workload vs ~265 ms `saaras:v4` STT).

---

## Product Tour

Built with **React 18, TypeScript, Tailwind CSS, `shadcn/ui`, and Recharts** — with Dark/Light theme parity and deep-linkable URLs (`?tab=overview|calls|autofix|guardrail&theme=dark|light`). The frontend consumes static JSON artifacts in demo mode or the local FastAPI API (`vaanieval serve`) for live waveform uploads, STFT/PSD inspection, and Bayes threshold (`τ*`) tuning.

### Overview Dashboard — Dark & Light Modes

<img src="docs/assets/overview-dark.png" alt="VaaniEval Overview Dashboard (Dark Mode)" width="100%" />

<details>
<summary><strong>View Light Mode</strong></summary>
<br />
<img src="docs/assets/overview-light.png" alt="VaaniEval Overview Dashboard (Light Mode)" width="100%" />
</details>

### Call Traces & Forensic Audio Inspector

Searchable trace table filtered by status bucket, dataset, and turn type (`?` vs `.`), paired with a sticky inspector displaying the Web Audio waveform player, STFT spectrogram, speaker-normalized `F0` pitch contour, Welch PSD curve, and concrete engineering diagnosis.

<img src="docs/assets/traces-inspector.png" alt="VaaniEval Call Traces and Forensic Inspector" width="100%" />

### 3-Arm Ablation, Keyterms & Bayes Cost Threshold (`τ*`)

<img src="docs/assets/autofix-ablation.png" alt="VaaniEval Auto-Fix 3-Arm Ablation and Calibration" width="100%" />

### 5-Line `VaaniGuard` SDK & Live Clip Tester

<img src="docs/assets/guardrail-sdk.png" alt="VaaniEval VaaniGuard SDK and Live Clip Tester" width="100%" />

---

## Verified Benchmark Results

Every figure below comes directly from live runs across **4 Sarvam AI APIs** (`saaras:v4`, `bulbul:v4-flash`, `mayura:v1`, `sarvam-105b`) using **`~14.48 / 1,000` credits total** on ungated `CC-BY-4.0` real Indian speech (`295` SQLite SHA-256 cached calls).

### 1. Live `saaras:v4` Sweep (`132` clips · `n_eff = 69.8` · `19` speaker groups)

| Metric | Measured Value | Details |
| :--- | :--- | :--- |
| **6-Status Outcome Triage** | `PASS` **60** · `ACOUSTIC_FAIL` **36** · `LINGUISTIC_DOMAIN_FAIL` **27** · `PROSODY_FLIP` **8** · `HARMLESS_DRIFT` **1** · `SYSTEM_FAULT` **0** | 4 active failure buckets + 2 non-failure statuses on real `saaras:v4` output |
| **Overall Failure Rate** | **53.8%** `[saved run Wilson CI: 45.3–62.1%, assumes independent clips]` | `runner.py` now reports speaker-level **cluster bootstrap 95% CI** (`group_id`, `n_boot=2000`) as primary alongside Wilson reference |
| **Cohort EB Fail Rates** | Hindi `?` **42.3%** (`n=24`) · Hindi `.` **35.2%** (`n=28`) · Marathi `?` **45.2%** (`n=24`) · Marathi `.` **56.3%** (`n=28`) · Hinglish **87.8%** (`n=28`) | Balanced Hindi & Marathi `?` turns (`24` each) |
| **Meta-Calibration (`42` traps)** | **VaaniEval `AUC = 0.994`** vs Vanilla WER `0.612` | Paired-bootstrap `ΔAUC = +0.382 [0.224–0.576]` · `κ = 0.901` vs `-0.105` |
| **Trap FNR / Valid-Indic FPR** | VaaniEval **12.5% / 0.0%** vs Vanilla WER **100.0% / 50.0%** | Eliminates false alarms on spoken numerals & Hinglish |
| **`saaras:v4` STT Latency** | **`p50 = 264.9 ms`** · `p90 = 358.4 ms` · `p95 = 447.7 ms` | `p99` suppressed per policy (`n < 300`) |
| **`VaaniGuard` CPU Latency** | **`p50 = 21.1 ms`** · `p95 = 22.7 ms` · `max = 26.1 ms` | Previously measured across `40` runs on reference hardware. Reproduce locally with `python scripts/bench_guard.py --runs 40 --warmup 5` |

### 2. Clean 3-Arm Ablation (`MUCS-Hinglish`, `n = 28` real 16 kHz clips)

| Arm | Configuration | Vanilla WER | Fair Indic WER | Pass Rate | Median Latency |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Arm A** | `mode=transcribe` (no keyterms) | `68.4%` | `67.4%` | `0.0%` | `287.6 ms` |
| **Arm B** | `mode=codemix` ONLY (no keyterms) | `52.2%` | **`51.1%`** (`-16.3 pp`) | **`10.7%`** | `271.0 ms` |
| **Arm C** | `mode=codemix` + 25 Auto-Fix `keyterms` | **`52.0%`** | **`50.9%`** (`-0.2 pp` extra) | **`10.7%`** | **`250.6 ms`** |

> **Key empirical finding:** **`98.6%`** of the `-16.5 pp` Hinglish WER drop came from switching `mode=transcribe → mode=codemix` — *not* from `keyterms` (`C vs B` = **`INCONCLUSIVE`**, Exact McNemar `p = 1.0`). Isolating both levers prevented falsely crediting `keyterms`.

### 3. Native `bulbul:v4-flash` Prompts & `sarvam-105b` Judge Stability

| Prompt Slug | Action | Language | Duration | Blind SNR | Speaker |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `hi_retry` | `RETRY` | `hi-IN` | `2.80 s` | **`34.4 dB`** | `aayan_hi_conversational` |
| `hi_confirm` | `CONFIRM` | `hi-IN` | `4.00 s` | **`42.4 dB`** | `aayan_hi_conversational` |
| `mr_retry` | `RETRY` | `mr-IN` | `3.76 s` | **`50.0 dB`** | `aayan_hi_conversational` |
| `en_retry` | `RETRY` | `en-IN` | `2.88 s` | **`17.2 dB`** | `aayan_hi_conversational` |

**`sarvam-105b` Judge Determinism (`temp=0`, 2× per pair, `0%` flip rate):**
- `"मुझे पाँच सौ रुपये चाहिए"` vs `"मुझे 500 रुपये चाहिए"` → `True` (valid equivalence)
- `"please mera order cancel mat karo"` vs `"please mera order cancel karo"` → `False` (caught negation)
- `"refund approved?"` vs `"refund approved."` → `True` *(LLM missed the `?` vs `.` flip)*
- `"doctor ne raat ko Dolo lene ko kaha"` vs `"Dolon"` → `True` *(LLM missed the medicine brand swap)*

### 4. Honest Negative ML Findings (`models/model_card.json`)

We report null and confounded results directly instead of chasing inflated AUC:

- **Acoustic risk predictor (`StratifiedGroupKFold`):** `LR AUC = 0.448`, `RF = 0.428`, `SNR-only = 0.584`, `dataset_id_cheat_audit = 0.622`, `BSS = -0.271`. Because both public corpora are clean near-field recordings (`median SNR 26.5 dB`), `saaras:v4` is noise-resistant there — errors stem from code-switch mode & vocabulary. Adding `10–20` real noisy phone clips into `data/custom/` is the intended next step to stress-test low-SNR prediction.
- **Balanced `?` vs `.` prosody ablation (`104` turns, `24` Hindi `?` + `24` Marathi `?`):** `language_shortcut_audit = 0.342` (confounding eliminated). `Text + Prev-Turn` achieved `AUC = 0.649 [0.518–0.771]`, `Fusion` `0.612 [0.515–0.735]`, and `Fourier F0 only` `0.476 [0.405–0.601]` — confirming conversational Hindi/Marathi WH-questions often fall in pitch, so lexical + dialogue context remain essential alongside `F0`.

### 5. Real Indian Telephony Field Validation (`4` Production Calls · `45` Turns · PII-Free)

Audited locally on `5.7` minutes of real Indian D2C order-confirmation & delivery calls across **Hindi (`hi-IN`)**, **Indian English (`en-IN`)**, and **Tamil (`ta-IN`)** (raw audio stays strictly local in gitignored `data/custom/` — zero PII committed):

| Real Production Catch | Language | Finding |
| :--- | :---: | :--- |
| **Silent Financial Amount Drop** | `ta-IN` | On a live order call (`₹399` + `₹100` delivery = `₹499`), `saaras:v4` `mode=codemix` silently dropped two zeroes to **`₹1 delivery charge`** — caught immediately by VaaniEval's numeric entity gate as a deceptive WER pass. |
| **D2C Brand Drift Without Keyterms** | `hi-IN` | Blind `mode=codemix` mangled the same brand (**"Deja Vu"**) two different ways in one call (**`"Dejagu"`** on Turn 12, **`"Dejahub"`** on Turn 14) — proving why keyterm Auto-Fix + CI regression gates matter. |
| **Live `?` vs `.` Prosody Flip** | `hi-IN` | Statement vs. question punctuation flipped between `transcribe` (`।`) and `codemix` (`?`); `VaaniGuard` flagged the exact turn for intonation confirmation. |
| **8 kHz PSTN Narrowband Calibration** | `hi-IN / en-IN / ta-IN` | Welch PSD exposed **`0.03%`** median energy `>3.4 kHz` across all 4 calls (including a `48 kHz` export containing upsampled 8 kHz PSTN audio). Adding narrowband PSTN calibration to `VaaniGuard` cut false alerts from **`95.6% → 20.0%` (`-75.6 pp`)** while keeping real prosody & OOD escalations intact. |

---

## Architecture

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for full module boundaries and statistical gates.

```mermaid
flowchart LR
    A["Real Audio (CC-BY-4.0 / Custom)"] --> B["Fourier DSP (spectral.py)"]
    A --> C["F0 Prosody + prev_turn (prosody.py)"]
    A --> D["Sarvam saaras:v4 + SQLite Cache"]
    B --> E["Beyond-WER Scorer & 5-Bucket Triage"]
    C --> E
    D --> E
    E --> F["3-Arm Ablation & Keyterm Miner (autofix.py)"]
    E --> G["VaaniGuard CPU SDK (~21 ms)"]
    F --> H["CI Regression Gate (vaanieval compare)"]
    G --> I["Native bulbul:v4-flash RETRY / CONFIRM"]
    E --> J["React + Recharts Explorer (web/)"]
```

---

## 5-Line `VaaniGuard` SDK

```python
from vaanieval import VaaniGuard

guard = VaaniGuard.from_bundle("models/", cost_fn=5.0, cost_fp=1.0)
decision = guard.check("call.wav", text=transcript, prev_turn=last_agent_line)

if decision.action in ("RETRY", "CONFIRM"):
    speak(decision.suggested_reply)
```

For concurrent execution with STT, use `await guard.check_parallel_with_stt(wav_path, stt_coro, prev_turn=...)`. This hides guard latency when STT latency exceeds guard CPU time, though it does not guarantee zero added latency on fast/local STT or CPU-contended hosts.

### What `VaaniGuard` Can and Cannot Detect

Because `VaaniGuard` runs at inference time **without a reference transcript**, it is an **acoustic and conversational risk guard**, not a semantic transcript verifier:

- **Can detect (`VaaniGuard.CAN_DETECT`):** low blind SNR proxy estimate, muffled high-frequency band (>3.4 kHz), 50/100/150 Hz hum, mic clipping, mid-sentence VAD cutoffs, silence hallucinations, ASR repetition loops, OOD spectral profiles, and ambiguous intonation cues (F0 + `prev_turn` context).
- **Cannot detect without a reference (`VaaniGuard.CANNOT_DETECT_WITHOUT_REFERENCE`):** OTP or digit substitutions (e.g. `502` → `520`), dropped negations (e.g. `"mat"`), proper-noun/brand swaps (e.g. `Dolo` → `Dolon`), or semantic entity swaps. Use the offline `vaanieval/score.py` evaluator with reference transcripts (and typed entity slots) for those checks.

### Evaluation Scope: Real Audio vs Synthetic Signals

VaaniEval prioritizes **real-audio evaluation** (`CC-BY-4.0` recordings) rather than claiming synthetic telephony noise as real benchmark performance. Synthetic waveforms are used strictly in unit tests and the standalone `python scripts/validate_snr.py` harness (which validates the blind SNR *proxy estimate* against known injected noise levels). Any future simulated cohort must set `dataset_type` to a non-`"real"` value so real and synthetic cohorts are never silently mixed.

### Punctuation vs Acoustic Prosody & Typed Entity Matching

- **Separated evidence sources:** `score_pair()` reports `question_mark_mismatch` (text punctuation) separately from `acoustic_prosody_mismatch` (F0 contour) and records `prosody_evidence_source` (`"text_punctuation"`, `"acoustic_f0"`, `"both"`, or `null`). A punctuation-only change is never reported as an acoustic prosody flip.
- **Order- & field-aware entity matching:** `match_critical_entities()` compares numeric tokens in utterance order (never sorted) and supports typed slots (`{"field": "otp", "value": "502"}`), reporting `swapped_slots`, `missing_values`, and `extra_values` distinctly.
- **Group-aware calibration:** `vaanieval/predict.py` uses `StratifiedGroupKFold` / `GroupKFold` splits inside `CalibratedClassifierCV` so no speaker `group_id` is shared across calibration train and validation folds.

---

## Quickstart

```bash
# 1. Install Python package & run offline verification suite (26 tests)
pip install -e ".[dev]"
pytest -q

# 2. Run meta-calibration gate vs Vanilla WER (zero API credits)
vaanieval calibrate --out runs/calibration.json

# 3. Fetch balanced ungated CC-BY-4.0 audio slices
vaanieval fetch --recordings 10 --questions 24 --statements 28 --mucs 28

# 4. Configure Sarvam API key (never committed; .env is gitignored)
cp .env.example .env

# 5. Run cached live benchmarks & regenerate bulbul:v4-flash prompts
python scripts/run_live_benchmarks.py
python scripts/generate_guard_prompts.py

# 6. Build frontend & launch live local server (http://127.0.0.1:8080)
cd web && npm install && npm run build && cd ..
vaanieval serve --port 8080
```

### Live Static Explorer on Vercel (Zero API Keys)

- **Production URL:** https://vaanieval-wheat.vercel.app

To deploy your own copy, import `Sage4017/VaaniEval` with **Root Directory = `web`** (`web/vercel.json` is pre-configured). Serves all real `saaras:v4` transcripts, `CC-BY-4.0` MP3 previews, `4` audited `bulbul:v4-flash` prompts, `132` STFT/PSD spectrograms, 3-arm ablation tables, calibration ROC, and interactive Bayes threshold slider with zero secrets.

---

## CLI & Local API Reference

| Command | Purpose |
| :--- | :--- |
| `vaanieval fetch` | Stream balanced Hindi/Marathi/Hinglish slices from ungated HF datasets |
| `vaanieval run` | Run Fourier + `F0` + optional ASR sweep (`--target sarvam\|webhook\|whisper`) with credit cap & cache |
| `vaanieval triage --run <json> --top 10` | Rank top-N calls to inspect first (works zero-label) |
| `vaanieval autofix` | Extract up to `50` ranked `saaras:v4` `keyterms` from failing turns |
| `vaanieval calibrate` | Score VaaniEval vs Vanilla WER across `42` labeled adversarial traps |
| `vaanieval compare <base> <cand>` | 3-state CI regression gate (`PASS` / `INCONCLUSIVE` / `REGRESSED`) |
| `vaanieval train` | Train `StratifiedGroupKFold` acoustic risk & prosody ablation models |
| `vaanieval predict <audio>` | Score one audio file via `VaaniGuard` on CPU (`<25 ms` median) |
| `vaanieval serve --port 8080` | Serve built dashboard + live FastAPI endpoints |

| Local FastAPI Endpoint | Description |
| :--- | :--- |
| `GET /api/health` | Runtime mode, Sarvam configuration status, model bundle & cache stats |
| `GET /api/runs` | List saved evaluation run JSONs under `runs/` with sample counts |
| `GET /api/runs/{run_id}` | Fetch a specific run JSON (guarded by `_safe_resolve_under`) |
| `GET /api/audio/{run_id}/{filename}` | Safely serve allowed audio/spectrogram artifacts (path-traversal protected) |
| `POST /api/predict` | Live `VaaniGuard` + Fourier + `F0` + PSD check for uploaded/mic audio (`≤5 MB`, `≤30 s`) |
| `POST /api/transcribe` | Live `saaras:v4` transcription proxy using local `.env` key |

Fault-injection coverage in `suites/fault_cases.yaml` (`HTTP_429`, `QuotaExhausted_402`, `HTTP_500`, `ReadTimeout`, `HTTP_503`) ensures provider errors are always classified as `SYSTEM_FAULT` and never silently scored as empty drops.

---

## License & Attribution

- **Source Code:** [MIT License](LICENSE)
- **Bundled Demo Audio & Transcripts (`web/public/demo/`):** **`CC-BY-4.0`** — [`sarvamai/indic-diarbench`](https://huggingface.co/datasets/sarvamai/indic-diarbench) & [`dianavdavidson/MUCS-Hinglish`](https://huggingface.co/datasets/dianavdavidson/MUCS-Hinglish)
- **Built for:** Sarvam AI Year-End Hackathon (`Open Initiative` track, Dec 2026)
