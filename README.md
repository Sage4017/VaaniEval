# VaaniEval — Voice QA & Auto-Fix Copilot for Indian Voice AI

> **Stop listening to 200 voice calls to find the 10 that broke.**  
> VaaniEval diagnoses *whether* an Indian voice AI transcript failed and *why* (**Harmless Indic Drift / Acoustic Failure / Linguistic Code-Switch / `?` vs `.` Prosody Flip / System Drop**), auto-extracts `saaras:v4` `keyterms` fixes, validates every claim with honest statistics, and ships a **`VaaniGuard`** runtime SDK that runs on CPU in parallel with STT (**`21.1 ms` p50 vs `264.9 ms` `saaras:v4` STT → `~0 ms` added latency**).

Built for the **Sarvam Year-End Hackathon (`Open Initiative` track)** — 100% standalone, MIT-licensed, **zero synthetic noise injection**.

---

## Live-Verified Results *(4 Sarvam APIs — Zero Fabricated Numbers)*

All datasets are **balanced, ungated `CC-BY-4.0` real Indian speech corpora** pulled live via `vaanieval fetch`:
- **`sarvamai/indic-diarbench`** (104 turns: **24 Hindi `?`, 28 Hindi `.`, 24 Marathi `?`, 28 Marathi `.`** with exact timestamps, `speaker_id`, `prev_turn`, real `?` punctuation, and inline English loanwords)
- **`dianavdavidson/MUCS-Hinglish`** (28 real 16 kHz Hindi-English code-switched segments with `speaker_id`, code-mix ratio, and exact `english_words` keyterms)

### 1. Balanced Live `saaras:v4` Sweep (`132` real clips · `n_eff = 69.8` · `19` groups · `0` underpowered cohorts · `~13.1` total credits)

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **5-Bucket Failure Triage (all 5 active)** | `PASS`: **60** · `ACOUSTIC_FAIL`: **36** · `LINGUISTIC_DOMAIN_FAIL`: **27** · `PROSODY_FLIP`: **8** · `HARMLESS_DRIFT`: **1** | Real `saaras:v4` output punctuation graded directly |
| **Overall Failure Rate** | **53.8%** `[95% Wilson CI: 45.3–62.1%]` | Driven heavily by `MUCS-Hinglish` script mismatch in `transcribe` mode |
| **Cohort Empirical Bayes Fail Rates** | Hindi `?` **42.3%** (n=24) · Hindi `.` **35.2%** (n=28) · Marathi `?` **45.2%** (n=24) · Marathi `.` **56.3%** (n=28) · Hinglish **87.8%** (n=28) | Balanced Hindi & Marathi `?` turns (`24` each!) |
| **`saaras:v4` STT Latency** | **`p50 = 264.9 ms` · `p90 = 358.4 ms` · `p95 = 447.7 ms`** | `p99` suppressed per policy (`n < 300`) |
| **`VaaniGuard` CPU Latency (40 runs)** | **`p50 = 21.1 ms` · `p95 = 22.7 ms` · `max = 26.1 ms`** | **12.5× faster than STT → `~0 ms` net added call latency** |

### 2. Live Auto-Fix A/B Lift (`MUCS-Hinglish`: `transcribe` → `codemix` + Top 25 Auto-Extracted `keyterms`)

| Metric | Baseline (`transcribe`) | Auto-Fix (`codemix` + 25 keyterms) | Delta |
| :--- | :---: | :---: | :---: |
| **Vanilla WER** | `68.4%` | **`52.0%`** | **`-16.4 pp`** |
| **Fair Indic WER (`nWER`)** | `67.4%` | **`50.9%`** | **`-16.5 pp`** |
| **Pass Rate (`Fixed / Regressed`)** | `0.0%` | **`10.7%` (`+3 / -0`)** | `+10.7 pp` *(Exact McNemar `p = 0.250`, `n=28`, `n_eff=5.5`)* |
| **Median Latency** | `264.9 ms` | **`249.1 ms`** | `-15.8 ms` |

*Top auto-extracted keyterms:* `slide`, `view`, `slides`, `click`, `tutorial`, `tuna`, `non-veg`, `fry`, `impress`, `beginner` (full 50 saved in `runs/keyterms.json`).

### 3. Live `bulbul` Regional Prompt Audio Audit + `mayura:v1` + `sarvam-105b` Judge

* **4 Playable Regional Guardrail Prompts (`web/public/demo/prompts/`, Fourier-audited):**
  * `hi-IN RETRY` (`2.99s`, **`SNR 50.0 dB`**, `hum_z 0.91`) · `hi-IN CONFIRM` (`3.93s`, **`SNR 50.0 dB`**, `hum_z 2.15`) · `mr-IN RETRY` (`3.07s`, **`SNR 50.0 dB`**, `hum_z 0.59`) · `en-IN RETRY` (`3.41s`, **`SNR 49.3 dB`**, `>3.4 kHz 1.20%`, `hum_z 0.58`). *(Generated via `bulbul:v3` fallback after catching `bulbul:v4-flash` speaker compatibility — default updated to `aayan_hi_conversational`.)*
* **`mayura:v1` Translate:** Verified live `HTTP 200` for cross-script Marathi → English checks.
* **`sarvam-105b` Judge Determinism (`temp=0`, 2× per pair):** **`0%` flip rate**:
  * `"मुझे पाँच सौ रुपये चाहिए"` vs `"मुझे 500 रुपये चाहिए"` → **`True`** ✅
  * `"please mera order cancel mat karo"` vs `"please mera order cancel karo"` → **`False`** ✅
  * `"refund approved?"` vs `"refund approved."` → **`True`** *(LLM missed the `?` vs `.` flip!)*
  * `"doctor ne raat ko Dolo lene ko kaha"` vs `"Dolon"` → **`True`** *(LLM missed the medicine-brand swap!)*
* **Meta-Calibration (`42` tricky traps):** **VaaniEval `AUC = 0.994`** vs **Vanilla WER `0.612`** (`Δ = +0.382`, Cohen's **`κ = 0.854`**).

### 4. Leak-Free ML & Honest Negative Findings (`models/model_card.json`)

* **Acoustic Risk Predictor (`StratifiedGroupKFold` on real `saaras:v4` failures):** `LR AUC = 0.448` · `RF = 0.428` · `SNR-only = 0.584` · `dataset_id_cheat_audit = 0.622` (`BSS = -0.271`). **Why we report this honestly:** on clean near-field studio recordings (`median SNR 26.5 dB`), `saaras:v4` is genuinely robust to room hum — failures are dominated by **code-switch script & domain vocabulary**, not acoustics!
* **Balanced `?` vs `.` Prosody Ablation (`104` turns, `24` Hindi `?` + `24` Marathi `?`):** `language_shortcut_audit = 0.342` (confounding eliminated!). **`Text + Prev-Turn` AUC `0.649`** `[0.518–0.771]` vs **`Fourier F0` AUC `0.476`** `[0.405–0.601]` vs **`Fusion` AUC `0.612`** `[0.515–0.735]` — showing natural conversational Hindi/Marathi WH-questions frequently fall in pitch, so **lexical/context cues + explicit `?` confirmation** are essential alongside `F0`.

---

## 5-Line Runtime Guardrail SDK

```python
from vaanieval import VaaniGuard

guard = VaaniGuard.from_bundle("models/", cost_fn=5.0, cost_fp=1.0)
decision = guard.check("call.wav", text=transcript, prev_turn=last_agent_line)

if decision.action == "RETRY":
    speak(decision.suggested_reply)   # Regional noise-retry prompt (hi-IN / mr-IN / en-IN)
elif decision.action == "CONFIRM":
    speak(decision.suggested_reply)   # Confirm ambiguous '?' vs '.' or borderline risk
```

Also includes `await guard.check_parallel_with_stt(wav_path, stt_coro, prev_turn=...)` for `~0 ms` net added call latency.

---

## Quickstart & Vercel Static Deploy

```bash
pip install -e ".[dev]"
pytest                                                     # 8/8 offline tests
vaanieval calibrate --out runs/calibration.json            # Meta-eval vs Vanilla WER
vaanieval fetch --recordings 10 --questions 24 --statements 28 --mucs 28
cp .env.example .env                                       # Add your SARVAM_API_KEY
python scripts/run_live_benchmarks.py                      # Cached live sweep + demo bundle
python scripts/generate_guard_prompts.py                   # Live bulbul TTS prompts + Fourier audit
cd web && npm install && npm run build && cd ..
vaanieval serve --port 8080                                # Live mic + upload UI + /api/predict
```

**Deploy Key-Free Static Explorer to Vercel:** import `Sage4017/VaaniEval` with **Root Directory = `web`** (`web/vercel.json` is pre-configured). Zero API keys required — serves live `saaras:v4` transcripts, `20` real `CC-BY-4.0` MP3 previews, `4` audited `bulbul` prompts, `132` STFT/PSD spectrograms, Auto-Fix A/B lift, calibration ROC, and interactive Bayes cost-ratio slider.

---

## License & Attribution
- Code: **MIT License** (`LICENSE`).
- Bundled demo audio & transcripts (`web/public/demo/`): **`CC-BY-4.0`** — `sarvamai/indic-diarbench` & `dianavdavidson/MUCS-Hinglish`.
