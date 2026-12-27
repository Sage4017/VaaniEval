# VaaniEval — Voice QA & Auto-Fix Copilot for Indian Voice AI

> **Stop listening to 200 voice calls to find the 10 that broke.**  
> VaaniEval diagnoses *whether* an Indian voice AI transcript failed and *why* (**Harmless Indic Drift / Acoustic Failure / Linguistic Code-Switch / `?` vs `.` Prosody Flip / System Drop**), auto-extracts `saaras:v4` `keyterms` fixes, validates every claim with honest statistics, and ships a **`VaaniGuard`** runtime SDK that runs on CPU in parallel with STT (**`26.0 ms` p50 vs `266.7 ms` `saaras:v4` STT → `~0 ms` added latency**).

Built for the **Sarvam Year-End Hackathon (`Open Initiative` track)** — 100% standalone, MIT-licensed, **zero synthetic noise injection**.

---

## Live-Verified Results *(Real `saaras:v4`, `mayura:v1`, `sarvam-105b` Runs — Zero Fabricated Numbers)*

All datasets are **ungated `CC-BY-4.0` real Indian speech corpora** pulled live via `vaanieval fetch`:
- **`sarvamai/indic-diarbench`** (90 Hindi & Marathi multi-speaker turns with exact timestamps, `speaker_id`, `prev_turn`, real `?` punctuation, and inline English loanwords)
- **`dianavdavidson/MUCS-Hinglish`** (28 real 16 kHz Hindi-English code-switched segments with `speaker_id`, code-mix ratio, and exact `english_words` keyterms)

### 1. Baseline Live `saaras:v4` Sweep (`118` real clips, `n_eff = 53.4`, `13` groups, `~8.9` credits total)

| Metric | Measured Value | Notes |
| :--- | :--- | :--- |
| **5-Bucket Failure Triage** | `PASS`: **51** · `ACOUSTIC_FAIL`: **35** · `LINGUISTIC_DOMAIN_FAIL`: **29** · `PROSODY_FLIP`: **3** | Real `saaras:v4` output punctuation graded directly |
| **Overall Failure Rate** | **56.8%** `[95% Wilson CI: 47.8–65.4%]` | Driven heavily by `MUCS-Hinglish` script mismatch (`100%` raw fail in `transcribe` mode!) |
| **Cohort Empirical Bayes Fail Rate** | Hindi `.` **39.7%** (n=32) · Marathi `.` **56.4%** (n=32) · Marathi `?` **43.2%** (n=24) · Hinglish **88.6%** (n=28) | Hindi `?` (n=2) auto-flagged `UNDERPOWERED` & shrunk to 55.6% |
| **`saaras:v4` Latency** | **`p50 = 266.7 ms` · `p90 = 379.5 ms` · `p95 = 416.9 ms`** | `p99` suppressed per policy (`n < 300`) |
| **`VaaniGuard` CPU Latency (40 runs)** | **`p50 = 26.0 ms` · `p95 = 28.1 ms` · `max = 32.8 ms`** | **10× faster than STT → `~0 ms` net added call latency** |

### 2. Live Auto-Fix A/B Lift (`MUCS-Hinglish`: `transcribe` → `codemix` + Top 25 Auto-Extracted `keyterms`)

| Metric | Baseline (`transcribe`) | Auto-Fix (`codemix` + 25 keyterms) | Delta |
| :--- | :---: | :---: | :---: |
| **Vanilla WER** | `68.4%` | **`52.0%`** | **`-16.4 pp`** |
| **Fair Indic WER (`nWER`)** | `67.4%` | **`50.9%`** | **`-16.5 pp`** |
| **Pass Rate (`Fixed / Regressed`)** | `0.0%` | **`10.7%` (`+3 / -0`)** | `+10.7 pp` *(Exact McNemar `p = 0.250`, `n=28`, `n_eff=5.5`)* |
| **Median Latency** | `266.7 ms` | **`262.4 ms`** | `-4.3 ms` |

*Top auto-extracted keyterms:* `slide`, `view`, `slides`, `click`, `non-veg`, `tutorial`, `fry`, `impress`, `protein`, `pane` (full 50 saved in `runs/keyterms.json`).

### 3. Evaluator Meta-Calibration & `sarvam-105b` Judge Blind-Spot Audit

* **Meta-Calibration (`42` tricky traps):** **VaaniEval `AUC = 0.994`** vs **Vanilla WER `0.612`** (`Δ = +0.382`, Cohen's **`κ = 0.854`**).
* **`sarvam-105b` Judge Determinism (`temp=0`, 2× per pair):** **`0%` flip rate** (100% deterministic):
  * `"मुझे पाँच सौ रुपये चाहिए"` vs `"मुझे 500 रुपये चाहिए"` → **`True`** ✅
  * `"please mera order cancel mat karo"` vs `"please mera order cancel karo"` → **`False`** ✅
  * `"refund approved?"` vs `"refund approved."` → **`True`** *(LLM missed the `?` vs `.` flip!)*
  * `"doctor ne raat ko Dolo lene ko kaha"` vs `"Dolon"` → **`True`** *(LLM missed the medicine-brand swap!)*

### 4. Leak-Free ML & Honest Limitations (`models/model_card.json`)

* **Acoustic Risk Predictor (`StratifiedGroupKFold` on real `saaras:v4` labels):** `LogisticRegression AUC = 0.660` `[0.404–0.837]` vs `SNR-only = 0.653` vs `RF = 0.518` vs `dataset_id_cheat_audit = 0.625` (`BSS = -0.024`). **Honest takeaway:** on near-field corpora (`median SNR 26.6 dB`), `saaras:v4` is robust to acoustics — failures are dominated by **code-switch script choice & domain vocabulary**, not 50 Hz hum! Adding genuinely noisy far-field calls is the next data lever.
* **`?` vs `.` Prosody Ablation (55 real `indic-diarbench` turns):** Raw medians confirm `?` turns end **`+1.24 st` higher** (`-2.04` vs `-3.28 st`) and fall less steeply (`-2.70` vs `-4.06 st/s`), while our `language_shortcut_audit = 0.649` honestly flagged that `hindi_question` had only `n=2` vs Marathi `n=24`.
* **Real bugs caught during development:** (1) Python `\b` failing on Devanagari matras in `score.py`, (2) 50 Hz hum Welch bin spacing in `spectral.py`, (3) literal `?` target leak in `prosody.py`, (4) `runner.py` grading heuristic `pred_q` instead of `saaras:v4`'s actual `?` punctuation.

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

Also supports parallel execution with STT via `await guard.check_parallel_with_stt(wav_path, stt_coro, prev_turn=...)`.

---

## Quickstart

```bash
pip install -e ".[dev]"
pytest                                                     # 8/8 offline tests
vaanieval calibrate --out runs/calibration.json            # Meta-eval vs Vanilla WER
vaanieval fetch --recordings 8 --questions 24 --statements 32 --mucs 28
cp .env.example .env                                       # Add your SARVAM_API_KEY
python scripts/run_live_benchmarks.py                      # Full cached live sweep + demo bundle
cd web && npm install && npm run build && cd ..
vaanieval serve --port 8080                                # Live local UI + /api/predict
```

### Deploy Key-Free Static Explorer to Vercel
Import this repo on Vercel with **Root Directory = `web`** (`web/vercel.json` is pre-configured). Zero API keys required — serves real `CC-BY-4.0` MP3 previews, STFT+PSD spectrograms, live `saaras:v4` transcripts, Auto-Fix A/B lift, calibration ROC, and interactive Bayes cost-threshold slider straight from `web/public/demo/`.

---

## License & Attribution
- Code: **MIT License** (`LICENSE`).
- Bundled demo audio & transcripts (`web/public/demo/`): **`CC-BY-4.0`** — `sarvamai/indic-diarbench` & `dianavdavidson/MUCS-Hinglish`.
