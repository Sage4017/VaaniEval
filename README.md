# VaaniEval — Voice QA & Auto-Fix Copilot for Indian Voice AI

> **Stop listening to 200 voice calls to find the 10 that broke.**  
> VaaniEval diagnoses *whether* an Indian voice AI transcript failed and *why* (**Harmless Indic Drift / Acoustic Failure / Linguistic Code-Switch / `?` vs `.` Prosody Flip / System Drop**), auto-extracts `saaras:v4` `keyterms` fixes, validates every claim with honest statistics, and ships a **`VaaniGuard`** runtime SDK that runs on CPU in parallel with STT.

Built for the **Sarvam Year-End Hackathon (`Open Initiative` track)** — 100% standalone, MIT-licensed, **zero synthetic noise injection**.

---

## Why VaaniEval Exists

Plain Word Error Rate (WER) fails Indian voice apps in two opposite directions:
1. **False Negatives:** *"cancel **mat** karo"* → *"cancel karo"*, `"refund approved?"` → `"refund approved."`, or a flipped dosage/amount scores **83–95% word accuracy** while breaking the action.
2. **False Positives:** *"मुझे पाँच सौ रुपये"* vs *"मुझे 500 रुपये"*, Devanagari digits (`४०२`), nukta variants (`बाज़ार`/`बाजार`), and inline glossing (`बॅलन्स(balance)`) get unfairly penalized.

VaaniEval fixes the full loop:
**Ingest (labeled OR raw unlabeled calls)** → **Triage (listen to Top-N first)** → **Auto-Fix (≤50 ranked `saaras:v4` `keyterms` + Before/After lift)** → **Export 5-line `VaaniGuard` SDK (`PROCEED` / `CONFIRM` / `RETRY` / `ESCALATE`)**.

---

## Real Measured Results *(Zero Fabricated Numbers)*

All datasets below are **ungated `CC-BY-4.0` real Indian speech corpora** pulled live via `vaanieval fetch`:
- **`sarvamai/indic-diarbench`** (Hindi & Marathi multi-speaker turns with exact timestamps, `speaker_id`, `prev_turn` context, real `?` punctuation, and inline English loanwords)
- **`dianavdavidson/MUCS-Hinglish`** (real 16 kHz Hindi-English code-switched audio with `speaker_id`, code-mix ratio, and exact `english_words` keyterms)

| Check | Measured Value | Notes |
| :--- | :--- | :--- |
| **Offline Unit Tests (`pytest`)** | **8 / 8 passed** | Zero network, zero API key required |
| **Real Corpus Analyzed** | **71 clips (`n_eff = 40.9`, 12 groups)** | 20 Hindi `.`, 20 Marathi `.`, 15 Marathi `?`, 16 Hinglish code-mix |
| **Real Acoustic Distribution** | Median SNR **`26.5 dB`**, `>3.4 kHz` **`0.49%`**, 50 Hz hum z **`1.08`** | Shows why naive `>4%` HF thresholds falsely flag human speech |
| **Meta-Calibration (`42` labeled traps)** | **VaaniEval AUC `0.994`** vs Vanilla WER **`0.612`** (`Δ = +0.382`) | Cohen's **κ = `0.854`** (honest residual misses retained) |
| **Dataset-ID Cheat Audit** | **`AUC = 0.493` [0.261–0.762]** | Confirms acoustic model does *not* cheat by recognizing dataset source |
| **Acoustic Risk Challenger (RF, `GroupKFold`)** | **`AUC = 0.974` [0.953–1.000]** | vs LR `0.655` & SNR-only `0.637` *(zero-key proxy — retrain on live ASR w/ key!)* |
| **Real `?` vs `.` Prosody Pitch Check** | **`?` ends `+1.24 st` higher** (`-2.04` vs `-3.28 st`) | Slope `-2.70` vs `-4.06 st/s` across 55 real `indic-diarbench` turns |
| **Leak-Free `?` vs `.` Audit Finding** | `language_shortcut_audit = 0.667` | **Caught real confounding:** first 2 Hindi recordings had `0` `?` turns (all `15` `?` came from Marathi!) — fixed default `--recordings 6` |
| **Auto-Fix Keyterms Extracted** | **50 ranked terms** | Saved in `runs/keyterms.json` & `web/public/demo/keyterms.json` |
| **`VaaniGuard` CPU Latency (40 runs)** | **`p50 = 65.1 ms`, `p95 = 74.7 ms`** | Pure CPU, zero LLM/network; runs in parallel with `saaras:v4` (~0 ms net added!) |

> **Honest Status on Live `saaras:v4` API Runs:** No `SARVAM_API_KEY` was present during initial v1 build, so **zero live ASR transcripts were fabricated**. Drop your Indus key into `.env` and run `vaanieval run --target sarvam --out runs/sarvam_base.json` followed by `vaanieval train-predictor --run runs/sarvam_base.json --out models/` to retrain `failure_predictor.joblib` on real `saaras:v4` outcomes.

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

## Quickstart (Local + Web Explorer)

```bash
# 1. Install (Python 3.10+)
pip install -e ".[dev]"

# 2. Run offline tests + calibration (zero API keys needed)
pytest
vaanieval calibrate --out runs/calibration.json

# 3. Pull real ungated CC-BY-4.0 audio (indic-diarbench + MUCS-Hinglish)
vaanieval fetch --recordings 6 --mucs 20 --out data/manifest.jsonl

# 4. Dry-run credit estimate, then run Sarvam saaras:v4 (add SARVAM_API_KEY to .env first)
cp .env.example .env
vaanieval run --target sarvam --dry-run
vaanieval run --target sarvam --out runs/baseline.json
vaanieval autofix --run runs/baseline.json --out runs/keyterms.json
vaanieval run --target sarvam --keyterms-file runs/keyterms.json --out runs/autofix.json
vaanieval compare runs/baseline.json runs/autofix.json

# 5. Train leak-free ML + 3-way prosody ablation & export report
vaanieval train-predictor --run runs/baseline.json --out models
vaanieval report runs/baseline.json --html out/report.html

# 6. Launch the interactive web interface (FastAPI + React Static/Live mode)
cd web && npm install && npm run build && cd ..
vaanieval serve --port 8080
```

### Deploy Key-Free Static Explorer to Vercel
Import this repo on Vercel with **Root Directory = `web`** (`web/vercel.json` is pre-configured). Zero API keys required — serves the real `CC-BY-4.0` MP3 previews, STFT spectrogram + Welch PSD PNGs, calibration ROC, prosody ablation, and interactive Bayes cost-threshold slider directly from `web/public/demo/`.

---

## Architecture & Statistical Rigor

- **`vaanieval/spectral.py`** — Analysis-only Fourier diagnostics (Welch Hann PSD, vectorized `P15/P85` blind SNR, `MAD z-score` 50/100/150 Hz Indian mains hum detector, band-energy ratios, STFT+PSD dark-slate plots). **Zero synthetic noise injection.**
- **`vaanieval/prosody.py`** — Speaker-normalized FFT-autocorrelation `F0` pitch contour (semitones vs speaker median, final ~1s) + punctuation-leak-free `prev_turn` echo & bilingual WH/polar cues.
- **`vaanieval/stats_utils.py`** — Wilson 95% CI + Rule of Three (`k=0`), speaker-clustered `n_eff` (ICC), cluster bootstrap, Exact McNemar's test, Wilcoxon signed-rank, Benjamini-Hochberg FDR, Empirical Bayes Beta-Binomial shrinkage, 3-state CI gate (`REGRESSION` / `INCONCLUSIVE` / `PASS`), Brier Skill Score, ECE, Bayes cost threshold `τ* = C_FP/(C_FP + C_FN)`, Cohen's κ, paired-bootstrap `ΔAUC`.
- **`vaanieval/predict.py`** — `StratifiedGroupKFold` ML failure predictor + Dataset-ID & Language-ID shortcut audits + `LedoitWolf` regularized Mahalanobis OOD abstention.
- **`vaanieval/score.py`** — Unicode-safe Indic text normalizer (fixes Python `\b` breaking on Devanagari matras!), `vanilla_wer` vs `fair_wer`, negation/unit/prosody mismatch detection, 5-bucket triage.
- **`vaanieval/adapters/sarvam.py` + `cache.py`** — Pure `httpx` client covering `saaras:v4`, `bulbul:v4-flash`, `mayura:v1`, and `sarvam-105b` with SHA-256 SQLite caching, `--dry-run`, retry/jitter on `429`/`5xx`, and hard stop on `402`.

---

## License & Attribution

- Code: **MIT License** (`LICENSE`).
- Bundled demo audio samples & transcripts (`web/public/demo/`): attributed under **`CC-BY-4.0`** to `sarvamai/indic-diarbench` and `dianavdavidson/MUCS-Hinglish`.
